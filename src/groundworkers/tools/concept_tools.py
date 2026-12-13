from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from functools import partial
from math import inf
from typing import Annotated, Any

from pydantic import BaseModel, Field

from groundworkers.base.ancestry import (
    AncestorDepth,
    PositiveConceptId,
    validate_ancestor_depth,
)
from groundworkers.base.concept_ids import MAX_OMOP_CONCEPT_ID
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.replies import ToolReply, fit_search_reply
from groundworkers.base.results import (
    fits_tool_budget,
    largest_fitting_response,
    trim_response_list,
    trim_response_lists,
)
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.services.graph import GraphService
from groundworkers.services.vocab import StandardConceptSelection, VocabService
from groundworkers.toolsets import Toolset

_ConceptClassIds = Annotated[
    list[Annotated[str, Field(min_length=1)]] | None,
    Field(
        min_length=1,
        max_length=20,
        description="Only descendants in these concept classes, for example ['Clinical Drug']. Use for drugs, where depth is not specificity.",
    ),
]


def _id_list(description: str) -> Any:
    return Annotated[
        list[Annotated[str, Field(min_length=1)]] | None,
        Field(min_length=1, max_length=20, description=description),
    ]


_ListVocabularyIds = _id_list("Exact vocabulary_id values, for example ['SNOMED'].")
_ListDomainIds = _id_list("OMOP domain_id values, for example ['Measurement'].")
_ListConceptClassIds = _id_list(
    "Exact concept_class_id values, for example ['Clinical Finding']."
)


class MapToStandardReply(ToolReply):
    source: dict[str, Any]
    standard_concepts: list[dict[str, Any]]
    value_concepts: list[dict[str, Any]]
    other_links: list[dict[str, Any]]


class ListedConcept(BaseModel):
    concept_id: int
    concept_name: str
    domain_id: str
    vocabulary_id: str
    concept_class_id: str
    standard_concept: str | None
    concept_code: str
    invalid_reason: str | None


class ConceptListReply(BaseModel):
    concepts: list[ListedConcept]
    total: int
    returned: int
    truncated: bool
    next_offset: int | None
    size_limited: bool
    limit: int
    offset: int
    vocabulary_ids: list[str] | None
    domain_ids: list[str] | None
    concept_class_ids: list[str] | None
    standard_concept: StandardConceptSelection
    active_only: bool


def _set_page_fields(
    response: dict[str, Any], *, list_key: str, size_limited: bool
) -> None:
    returned = len(response[list_key])
    next_offset = response["offset"] + returned
    more = next_offset < response["total"]
    response.update(
        returned=returned,
        truncated=more,
        next_offset=next_offset if more else None,
        size_limited=size_limited,
    )


def _set_counted_fields(
    response: dict[str, Any], *, list_key: str, size_limited: bool
) -> None:
    response.update(
        returned=len(response[list_key]),
        size_limited=size_limited,
    )


def _set_ancestor_fields(response: dict[str, Any], *, size_limited: bool) -> None:
    _set_counted_fields(response, list_key="ancestors", size_limited=size_limited)
    response["selection_complete"] = not size_limited


def _fit_counted_list(
    response: dict[str, Any],
    list_key: str,
    set_fields: Callable[..., None],
) -> dict[str, Any]:
    """Fill the count fields, then trim ``list_key`` and refill them if over budget."""
    set_fields(response, size_limited=False)
    result, _ = trim_response_list(
        response, list_key, update_trimmed=partial(set_fields, size_limited=True)
    )
    return result


def _fit_paths(response: dict[str, Any]) -> dict[str, Any]:
    fitted = _fit_counted_list(
        response, "paths", partial(_set_counted_fields, list_key="paths")
    )
    if response["paths"] and not fitted.get("error") and not fitted["paths"]:
        return {
            "error": True,
            "code": "QUERY_ERROR",
            "message": "Response metadata exceeds the size budget. Try a narrower request.",
        }
    return fitted


def _fit_relationships(response: dict[str, Any]) -> dict[str, Any]:
    """Cap both directions at the same row count, keeping each direction's leading rows."""
    response = {**response, "size_limited": False}
    outbound, inbound = response["outbound"], response["inbound"]

    def capped(count: int) -> dict[str, Any]:
        returned = min(count, len(outbound)) + min(count, len(inbound))
        return {
            **response,
            "outbound": outbound[:count],
            "inbound": inbound[:count],
            "returned": returned,
            "truncated": returned < response["total"],
            "size_limited": True,
        }

    if fits_tool_budget(response):
        return response
    fitted = largest_fitting_response(capped, max(len(outbound), len(inbound)))
    if fitted is None:
        # Metadata alone is over budget; this returns the bounded error.
        fitted, _ = trim_response_lists(capped(0), ("outbound", "inbound"))
    return fitted


def _neighbors_by_depth(
    seed: int, edges: list[dict[str, Any]], neighbors: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    outgoing: defaultdict[int, list[int]] = defaultdict(list)
    for edge in edges:
        outgoing[edge["subject_id"]].append(edge["object_id"])

    depth = {seed: 0}
    frontier = deque([seed])
    while frontier:
        subject = frontier.popleft()
        for neighbor in outgoing[subject]:
            if neighbor not in depth:
                depth[neighbor] = depth[subject] + 1
                frontier.append(neighbor)
    return sorted(
        neighbors,
        key=lambda row: (depth.get(row["concept_id"], inf), row["concept_id"]),
    )


def _set_limited_neighborhood(response: dict[str, Any]) -> None:
    neighbor_ids = {row["concept_id"] for row in response["neighbors"]}
    kept_ids = {response["concept_id"], *neighbor_ids}
    response.update(
        neighbor_count=len(response["neighbors"]),
        edges=[
            edge
            for edge in response["edges"]
            if edge["subject_id"] in kept_ids and edge["object_id"] in kept_ids
        ],
        terminated_early=True,
        terminated_reason="response_size",
    )


def _fit_neighborhood(
    response: dict[str, Any], *, include_edges: bool
) -> dict[str, Any]:
    edges = response["edges"]
    result, _ = trim_response_list(
        response if include_edges else {**response, "edges": []},
        "neighbors",
        order_for_trim=partial(_neighbors_by_depth, response["concept_id"], edges),
        update_trimmed=_set_limited_neighborhood,
    )
    return result


def register_concept_tools(
    server: GroundworkersMCPServer, graph_service: GraphService
) -> None:
    """Register deterministic concept lookup tools against the MCP server.

    These tools take a known identifier (concept_id, vocabulary+code) and return
    a fact — they are deterministic lookups, not text matching.

    For free-text grounding see resolver_tools.py.
    For direct lexical search with retrieval signals see search_tools.py.
    """

    @server.tool(
        "concept_get",
        toolsets=(Toolset.LOOKUP,),
        required_backends=("omop_graph",),
        cost_class="point",
        data_class="vocabulary",
    )
    def concept_get(
        concept_id: Annotated[int, Field(description="OMOP concept_id.")],
    ) -> dict[str, Any]:
        """Look up one concept by concept_id: name, vocabulary, domain, class and standard flag.
        Use it to verify a candidate before answering. To find concepts from text, use
        concept_candidate_bundle."""
        if not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID:
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_id must be a positive integer",
            }
        try:
            concept = graph_service.get_concept(concept_id)
            if concept is None:
                return {
                    "error": True,
                    "code": "NOT_FOUND",
                    "message": f"Concept {concept_id} was not found",
                }
            return concept
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_by_code",
        toolsets=(Toolset.LOOKUP,),
        required_backends=("omop_graph",),
        cost_class="point",
        data_class="vocabulary",
    )
    def concept_by_code(
        vocabulary_id: Annotated[
            str, Field(description="Exact vocabulary_id, for example ICD10CM or LOINC.")
        ],
        concept_code: Annotated[
            str, Field(description="The code as it appears in that vocabulary.")
        ],
    ) -> dict[str, Any]:
        """Look up concepts by vocabulary_id and concept_code. A shared code can match multiple
        concepts; valid concepts are returned when any exist, otherwise all matching concepts are
        returned. Use it for codes that appear in source data or tool results. Codes recalled from
        memory are often wrong; to find a concept by its meaning, search with
        concept_candidate_bundle."""
        if not vocabulary_id.strip():
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "vocabulary_id must be a non-empty string",
            }
        if not concept_code.strip():
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_code must be a non-empty string",
            }
        try:
            concepts = graph_service.get_concept_by_code(vocabulary_id, concept_code)
            if not concepts:
                return {
                    "error": True,
                    "code": "NOT_FOUND",
                    "message": f"Concept {vocabulary_id}:{concept_code} was not found",
                    "hint": (
                        "No concept has that code in that vocabulary. If the code was recalled "
                        "from memory rather than seen in the source or a tool result, search "
                        "by meaning with concept_candidate_bundle instead."
                    ),
                }
            return {"concepts": concepts}
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_ancestors",
        toolsets=(
            Toolset.GRAPH,
            Toolset.MAPPING,
        ),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    def concept_ancestors(
        concept_id: Annotated[
            PositiveConceptId, Field(description="The more specific concept.")
        ],
        max_depth: Annotated[
            AncestorDepth,
            Field(description="Maximum stored separation, 0-20. Default 5."),
        ] = 5,
    ) -> dict[str, Any]:
        """List broader concepts above a concept (stored OMOP hierarchy). Use it to check whether a
        candidate is more specific than the source supports, or to find a generalisation when no
        exact match exists. max_depth bounds stored separation, not hops; zero separation does
        not mean the concepts are interchangeable."""
        if not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID:
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_id must be a positive integer",
            }
        safe_depth = validate_ancestor_depth(max_depth)
        try:
            ancestors = graph_service.get_ancestors(concept_id, safe_depth)
            return _fit_counted_list(
                {
                    "concept_id": concept_id,
                    "ancestors": ancestors,
                    "total": len(ancestors),
                    "ancestry_source": "concept_ancestor",
                    "distance_metric": "min_levels_of_separation",
                    "max_depth": safe_depth,
                    "include_self": False,
                },
                "ancestors",
                _set_ancestor_fields,
            )
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_descendants",
        toolsets=(
            Toolset.GRAPH,
            Toolset.MAPPING,
        ),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    def concept_descendants(
        concept_id: Annotated[int, Field(description="The broader concept.")],
        max_depth: Annotated[
            int,
            Field(
                ge=1,
                le=10,
                description="Levels below to include (hierarchy hops). Default 3.",
            ),
        ] = 3,
        limit: Annotated[
            int,
            Field(ge=1, le=500, description="Maximum descendants to return."),
        ] = 50,
        offset: Annotated[
            int,
            Field(ge=0, description="Number of descendants to skip."),
        ] = 0,
        concept_class_ids: _ConceptClassIds = None,
    ) -> dict[str, Any]:
        """List more specific concepts below a concept (stored OMOP hierarchy, up to max_depth
        levels). Use it after picking a candidate, to check whether a more specific standard
        concept matches every qualifier the source states (for example specimen, site, route or
        form). Each result has domain_id, standard_concept and depth. Results are ordered by depth
        then concept_id. The response includes total, returned and truncated.
        Continue size-limited pages with next_offset."""
        if not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID:
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_id must be a positive integer",
            }
        try:
            page = graph_service.get_descendants(
                concept_id,
                max_depth,
                limit=limit,
                offset=offset,
                concept_class_ids=concept_class_ids,
            )
            class_filter = (
                {"concept_class_ids": concept_class_ids} if concept_class_ids else {}
            )
            return _fit_counted_list(
                {
                    "concept_id": concept_id,
                    "descendants": page["descendants"],
                    "total": page["total"],
                    "limit": limit,
                    "offset": offset,
                    "max_depth": max_depth,
                    **class_filter,
                },
                "descendants",
                partial(_set_page_fields, list_key="descendants"),
            )
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_relationships",
        toolsets=(Toolset.GRAPH,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    def concept_relationships(
        concept_id: Annotated[int, Field(description="OMOP concept_id.")],
        limit: Annotated[
            int, Field(ge=1, le=500, description="Maximum rows per direction.")
        ] = 50,
        relationship_ids: Annotated[
            list[str] | None,
            Field(
                description='Keep only these relationship IDs, for example "Maps to", "Is a", or "Has Module".'
            ),
        ] = None,
        predicate_kinds: Annotated[
            list[str] | None,
            Field(
                description="Relationship kinds, including METADATA; an unknown kind is rejected. METADATA is omitted by default."
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Lists direct relationships by direction, up to 50 rows each (`limit` 1..500).
        `truncated` and `relationship_counts` show matching rows omitted by the limit. Filter
        with `relationship_ids` or `predicate_kinds`. Rows sort mapping relationships first,
        then hierarchy, then other relationships; each group sorts by relationship and concept ID.

        Cross-domain edges are included. The default omits METADATA relationships such as
        module and status bookkeeping; pass `predicate_kinds=["METADATA"]` to include them, or
        name a specific metadata relationship with `relationship_ids` (for example, "Has Module").
        An empty `predicate_kinds` list selects no kinds.
        """
        if not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID:
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_id must be a positive integer",
            }
        try:
            return _fit_relationships(
                graph_service.get_edges(
                    concept_id,
                    limit=limit,
                    relationship_ids=relationship_ids,
                    predicate_kinds=predicate_kinds,
                )
            )
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_equivalency_path",
        toolsets=(Toolset.GRAPH,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    def concept_equivalency_path(
        source_id: int,
        target_id: int,
        allow_hierarchical_traversal: bool = False,
        max_depth: Annotated[int, Field(ge=2, le=15)] = 8,
    ) -> dict[str, Any]:
        """Shortest equivalence path between two concepts over classified IDENTITY edges such as
        Maps to, same_as, and replacement links. Identity excludes value mappings, brand names,
        ATC lateral links, and cross-vocabulary rows that are not equivalences. The default
        excludes METADATA and does not pass through deprecated concepts. `max_depth` bounds the
        total number of edges in the path. With
        allow_hierarchical_traversal=true it may also step up or down the hierarchy, so the link
        found can be broader than an exact equivalence. When a result is cut to fit, the reply is
        marked `size_limited=true`."""
        # Identity traversal always allows cross-domain edges and excludes attribute,
        # composition and association edges. Hierarchy traversal is optional.
        if any(
            not 1 <= value <= MAX_OMOP_CONCEPT_ID for value in (source_id, target_id)
        ):
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "source_id and target_id must be positive integers",
            }
        try:
            result = graph_service.find_equivalency_path(
                source_id, target_id, max_depth, allow_hierarchical_traversal
            )
            response = {
                "source_id": source_id,
                "target_id": target_id,
                **result,
                "total": len(result["paths"]),
            }
            return _fit_paths(response)
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_path",
        toolsets=(Toolset.GRAPH,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    def concept_path(
        source_id: int,
        target_id: int,
        max_depth: Annotated[int, Field(ge=2, le=15)] = 8,
        within_domain: bool = True,
    ) -> dict[str, Any]:
        """Shortest path between two known concepts over classified relationship types, excluding
        METADATA by default. `max_depth` bounds the total number of edges in the path. Deprecated
        concepts are not used as intermediate nodes by default. `within_domain=true` (default)
        keeps both ends of every edge in one domain; set it false to cross domains through
        attribute edges such as finding site. When a result is cut to fit, the reply is marked
        `size_limited=true`."""
        if any(
            not 1 <= value <= MAX_OMOP_CONCEPT_ID for value in (source_id, target_id)
        ):
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "source_id and target_id must be positive integers",
            }
        try:
            result = graph_service.find_path(
                source_id, target_id, max_depth, within_domain=within_domain
            )
            response = {
                "source_id": source_id,
                "target_id": target_id,
                **result,
                "total": len(result["paths"]),
            }
            return _fit_paths(response)
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_neighbors",
        toolsets=(Toolset.GRAPH,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    def concept_neighbors(
        concept_id: int,
        max_depth: Annotated[int, Field(ge=1, le=4)] = 2,
        predicate_kinds: Annotated[
            list[str] | None,
            Field(
                description="Relationship kinds, including METADATA; an unknown kind is rejected. METADATA is omitted by default."
            ),
        ] = None,
        max_nodes: Annotated[
            int,
            Field(
                ge=2,
                le=500,
                description="Maximum concepts, including the starting concept.",
            ),
        ] = 100,
        include_edges: bool = True,
    ) -> dict[str, Any]:
        """Explore linked concepts across relationship types and domains, up to four hops. Use
        when the relation is unknown; use concept_path for a route or ancestors/descendants for
        hierarchy. `max_nodes` counts the start; neighbors may include `invalid_reason`.
        METADATA relationships are omitted by default; request `predicate_kinds=["METADATA"]` to
        include module, status, and other bookkeeping links. An empty kind list selects no edges.
        When a result is cut to fit, request fewer nodes or set include_edges=false."""
        # Follow outgoing edges across domains. predicate_kinds accepts HIERARCHY,
        # IDENTITY, ATTRIBUTE, COMPOSITION, ASSOCIATION and METADATA. terminated_early and
        # terminated_reason disclose truncation.
        # include_edges retains discovered-subgraph edges and their predicate_kind.
        if not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID:
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_id must be a positive integer",
            }
        try:
            # Edges also establish hop distance when the caller hides them.
            response = graph_service.get_neighbors(
                concept_id=concept_id,
                max_depth=max_depth,
                predicate_kinds=predicate_kinds,
                max_nodes=max_nodes,
                include_edges=True,
            )
            return _fit_neighborhood(response, include_edges=include_edges)
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_associations",
        toolsets=(Toolset.GRAPH,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    def concept_associations(
        concept_id: int,
        direction: str = "out",
        predicate_subkinds: list[str] | None = None,
        active_only: bool = True,
        limit: Annotated[
            int, Field(ge=1, le=200, description="Maximum rows per direction.")
        ] = 50,
    ) -> dict[str, Any]:
        """List a concept's clinical or therapeutic association edges (for example regimen to
        component drugs, drug to indication), each with the related concept's standard flag and
        `invalid_reason`.
        Defining attributes such as finding site are ATTRIBUTE edges; use concept_neighbors for
        those."""
        # direction selects outgoing, incoming or both directions. predicate_subkinds
        # narrows classification subkinds; active_only excludes invalid relationships.
        # The edge limit is bounded to 1..200 per direction.
        if not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID:
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_id must be a positive integer",
            }
        if direction not in ("out", "in", "both"):
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "direction must be 'out', 'in', or 'both'",
            }
        try:
            return graph_service.get_associations(
                concept_id,
                direction=direction,
                predicate_subkinds=predicate_subkinds,
                active_only=active_only,
                limit=limit,
            )
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_extended_inheritance",
        toolsets=(Toolset.GRAPH,),
        required_backends=("omop_graph",),
        cost_class="neighbourhood",
        data_class="vocabulary",
    )
    def concept_extended_inheritance(
        concept_id: int,
        direction: str = "out",
        predicate_subkinds: list[str] | None = None,
        active_only: bool = True,
        limit: Annotated[
            int, Field(ge=1, le=200, description="Maximum rows per direction.")
        ] = 50,
    ) -> dict[str, Any]:
        """Raw single-hop hierarchy edges from concept_relationship, including classification (for
        example ATC) and cross-vocabulary links. Use concept_ancestors or concept_descendants
        for ordinary is-a questions; use this only for classification membership or
        cross-vocabulary hierarchy edges."""
        # Raw hierarchy edges include taxonomic and categorical subkinds, non-standard
        # endpoints and cross-vocabulary links. direction, predicate_subkinds and
        # active_only filters edges; limit is bounded to 1..200 per direction.
        if not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID:
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_id must be a positive integer",
            }
        if direction not in ("out", "in", "both"):
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "direction must be 'out', 'in', or 'both'",
            }
        try:
            return graph_service.get_extended_inheritance(
                concept_id,
                direction=direction,
                predicate_subkinds=predicate_subkinds,
                active_only=active_only,
                limit=limit,
            )
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool(
        "concept_map_to_standard",
        toolsets=(Toolset.MAPPING_ADVANCED,),
        required_backends=("omop_graph",),
        cost_class="point",
        data_class="vocabulary",
        effect_class="read",
        result_model=MapToStandardReply,
    )
    def concept_map_to_standard(
        vocabulary_id: Annotated[
            str, Field(min_length=1, description="Exact source vocabulary ID.")
        ],
        concept_code: Annotated[
            str, Field(min_length=1, description="Source concept code.")
        ],
    ) -> dict[str, Any]:
        """Map a source vocabulary code to standard concepts and associated values or units.

        Use concept_navigate_to_standard for IDs. When cut to fit, see truncation.
        """
        if not vocabulary_id.strip():
            raise GroundworkersError(
                "INVALID_INPUT",
                "Supply a non-empty vocabulary ID.",
                target="vocabulary_id",
            )
        if not concept_code.strip():
            raise GroundworkersError(
                "INVALID_INPUT",
                "Supply a non-empty concept code.",
                target="concept_code",
            )
        try:
            result = graph_service.map_to_standard(vocabulary_id, concept_code)
        except GroundworkersError as exc:
            raise GroundworkersError(
                exc.code,
                exc.message,
                target=exc.target or "concept_code",
                hint=exc.hint,
            ) from exc
        result["status"] = (
            "ok"
            if result["standard_concepts"] or result["value_concepts"]
            else "no_match"
        )
        return fit_search_reply(
            result, "other_links", "value_concepts", "standard_concepts"
        )


def register_concept_list_tool(
    server: GroundworkersMCPServer, vocab_service: VocabService
) -> None:
    """Register filter-only concept listing, which needs the vocabulary service."""

    @server.tool(
        "concept_list",
        toolsets=(Toolset.LOOKUP,),
        required_backends=("omop_graph",),
        cost_class="scan",
        data_class="vocabulary",
        result_model=ConceptListReply,
    )
    def concept_list(
        vocabulary_ids: _ListVocabularyIds = None,
        domain_ids: _ListDomainIds = None,
        concept_class_ids: _ListConceptClassIds = None,
        standard_concept: Annotated[
            StandardConceptSelection,
            Field(
                description="S standard, C classification, non_standard (neither) or any."
            ),
        ] = "any",
        active_only: Annotated[
            bool, Field(description="Only concepts with no invalid_reason.")
        ] = True,
        limit: Annotated[
            int, Field(ge=1, le=500, description="Maximum concepts to return.")
        ] = 100,
        offset: Annotated[
            int,
            Field(
                ge=0, le=MAX_OMOP_CONCEPT_ID, description="Number of concepts to skip."
            ),
        ] = 0,
    ) -> dict[str, Any]:
        """List concepts by vocabulary_ids, domain_ids and concept_class_ids, with no search
        text. Use it to enumerate a vocabulary, domain or class, especially a small local one,
        for example its non-standard concepts. At least one of the three filters is required.
        To find a concept by meaning or name, use concept_candidate_bundle instead. Results are
        ordered by concept_id; total counts every match. Continue with next_offset."""
        if not (vocabulary_ids or domain_ids or concept_class_ids):
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": (
                    "Give at least one of vocabulary_ids, domain_ids or concept_class_ids."
                ),
                "hint": "system_vocabulary_catalogue lists the vocabularies in this CDM.",
            }
        try:
            page = vocab_service.list_concepts(
                vocabulary_ids=vocabulary_ids,
                domain_ids=domain_ids,
                concept_class_ids=concept_class_ids,
                standard_concept=standard_concept,
                active_only=active_only,
                limit=limit,
                offset=offset,
            )
        except GroundworkersError as exc:
            return exc.to_dict()
        return _fit_counted_list(
            {
                "concepts": page["concepts"],
                "total": page["total"],
                "limit": limit,
                "offset": offset,
                "vocabulary_ids": vocabulary_ids,
                "domain_ids": page["domain_ids"],
                "concept_class_ids": concept_class_ids,
                "standard_concept": standard_concept,
                "active_only": active_only,
            },
            "concepts",
            partial(_set_page_fields, list_key="concepts"),
        )
