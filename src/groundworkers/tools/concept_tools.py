from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from groundworkers.base.ancestry import (
    AncestorDepth,
    PositiveConceptId,
    validate_ancestor_depth,
)
from groundworkers.base.concept_ids import MAX_OMOP_CONCEPT_ID
from groundworkers.base.errors import GroundworkersError
from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.services.graph import GraphService
from groundworkers.toolsets import Toolset

_ConceptClassIds = Annotated[
    list[Annotated[str, Field(min_length=1)]] | None,
    Field(
        min_length=1,
        max_length=20,
        description="Only descendants in these concept classes, for example ['Clinical Drug']. Use for drugs, where depth is not specificity.",
    ),
]


def register_concept_tools(
    server: GroundworkersMCPServer, graph_service: GraphService
) -> None:
    """Register deterministic concept lookup tools against the MCP server.

    These tools take a known identifier (concept_id, vocabulary+code) and return
    a fact — they are deterministic lookups, not text matching.

    For free-text grounding see resolver_tools.py.
    For direct lexical search with retrieval signals see search_tools.py.
    """

    @server.tool("concept_get", toolsets=(Toolset.LOOKUP,))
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

    @server.tool("concept_by_code", toolsets=(Toolset.LOOKUP,))
    def concept_by_code(
        vocabulary_id: Annotated[
            str, Field(description="Exact vocabulary_id, for example ICD10CM or LOINC.")
        ],
        concept_code: Annotated[
            str, Field(description="The code as it appears in that vocabulary.")
        ],
    ) -> dict[str, Any]:
        """Look up one concept by vocabulary_id and concept_code. Use it for codes that appear in
        the source data or in tool results. Codes recalled from memory are often wrong; to find
        a concept by its meaning, search with concept_candidate_bundle."""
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

    @server.tool("concept_ancestors", toolsets=(Toolset.GRAPH, Toolset.MAPPING))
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
            return {
                "concept_id": concept_id,
                "ancestors": ancestors,
                "ancestry_source": "concept_ancestor",
                "distance_metric": "min_levels_of_separation",
                "max_depth": safe_depth,
                "include_self": False,
                "selection_complete": True,
            }
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool("concept_descendants", toolsets=(Toolset.GRAPH, Toolset.MAPPING))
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
        then concept_id; limit defaults to 50 (range 1..500), offset defaults to 0, and the response
        includes total, returned and truncated."""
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
            descendants = page["descendants"]
            returned = len(descendants)
            class_filter = (
                {"concept_class_ids": concept_class_ids} if concept_class_ids else {}
            )
            return {
                "concept_id": concept_id,
                "descendants": descendants,
                "total": page["total"],
                "returned": returned,
                "truncated": offset + returned < page["total"],
                "limit": limit,
                "offset": offset,
                "max_depth": max_depth,
                **class_filter,
            }
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool("concept_relationships", toolsets=(Toolset.GRAPH,))
    def concept_relationships(
        concept_id: Annotated[int, Field(description="OMOP concept_id.")],
        limit: Annotated[int, Field(ge=1, le=500, description="Maximum rows per direction.")] = 50,
        relationship_ids: Annotated[
            list[str] | None,
            Field(
                description='Keep only these relationship IDs, for example "Maps to" or "Is a".'
            ),
        ] = None,
        predicate_kinds: Annotated[
            list[str] | None,
            Field(
                description="Relationship kinds; an unknown kind is rejected with the valid values."
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Lists direct relationships by direction, up to 50 rows each (`limit` 1..500).
        `truncated` and `relationship_counts` show matching rows omitted by the limit. Filter
        with `relationship_ids` or `predicate_kinds`. Rows sort mapping relationships first,
        then hierarchy, then other relationships; each group sorts by relationship and concept ID.

        Cross-domain edges are included.
        """
        if not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID:
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_id must be a positive integer",
            }
        try:
            return graph_service.get_edges(
                concept_id,
                limit=limit,
                relationship_ids=relationship_ids,
                predicate_kinds=predicate_kinds,
            )
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool("concept_equivalency_path", toolsets=(Toolset.GRAPH,))
    def concept_equivalency_path(
        source_id: int,
        target_id: int,
        allow_hierarchical_traversal: bool = False,
        max_depth: Annotated[int, Field(ge=2, le=15)] = 8,
    ) -> dict[str, Any]:
        """Shortest equivalence path between two concepts over identity edges (Maps to, same_as,
        cross-vocabulary equivalence and replacement links). With
        allow_hierarchical_traversal=true it may also step up or down the hierarchy, so the link
        found can be broader than an exact equivalence."""
        # Identity traversal always allows cross-domain edges and excludes attribute,
        # composition and association edges. Hierarchy traversal is optional.
        if any(not 1 <= value <= MAX_OMOP_CONCEPT_ID for value in (source_id, target_id)):
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "source_id and target_id must be positive integers",
            }
        try:
            result = graph_service.find_equivalency_path(
                source_id, target_id, max_depth, allow_hierarchical_traversal
            )
            return {"source_id": source_id, "target_id": target_id, **result}
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool("concept_path", toolsets=(Toolset.GRAPH,))
    def concept_path(
        source_id: int,
        target_id: int,
        max_depth: Annotated[int, Field(ge=2, le=15)] = 8,
        within_domain: bool = True,
    ) -> dict[str, Any]:
        """Shortest path between two known concepts over any relationship type. within_domain=true
        (default) keeps both ends of every edge in one domain; set it false to cross domains
        through attribute edges such as finding site."""
        if any(not 1 <= value <= MAX_OMOP_CONCEPT_ID for value in (source_id, target_id)):
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "source_id and target_id must be positive integers",
            }
        try:
            result = graph_service.find_path(
                source_id, target_id, max_depth, within_domain=within_domain
            )
            return {"source_id": source_id, "target_id": target_id, **result}
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool("concept_neighbors", toolsets=(Toolset.GRAPH,))
    def concept_neighbors(
        concept_id: int,
        max_depth: Annotated[int, Field(ge=1, le=4)] = 2,
        predicate_kinds: Annotated[
            list[str] | None,
            Field(
                description="Relationship kinds; an unknown kind is rejected with the valid values."
            ),
        ] = None,
        max_nodes: Annotated[
            int,
            Field(ge=2, le=500, description="Maximum concepts, including the starting concept."),
        ] = 100,
        include_edges: bool = True,
    ) -> dict[str, Any]:
        """Explore linked concepts across relationship types and domains, up to four hops. Use
        when the relation is unknown; use concept_path for a route or ancestors/descendants for
        hierarchy. `max_nodes` counts the start; neighbors may include `invalid_reason`."""
        # Follow outgoing edges across domains. predicate_kinds accepts HIERARCHY,
        # IDENTITY, ATTRIBUTE, COMPOSITION and ASSOCIATION. terminated_early and
        # terminated_reason disclose truncation.
        # include_edges retains discovered-subgraph edges and their predicate_kind.
        if not 1 <= concept_id <= MAX_OMOP_CONCEPT_ID:
            return {
                "error": True,
                "code": "INVALID_INPUT",
                "message": "concept_id must be a positive integer",
            }
        try:
            return graph_service.get_neighbors(
                concept_id=concept_id,
                max_depth=max_depth,
                predicate_kinds=predicate_kinds,
                max_nodes=max_nodes,
                include_edges=include_edges,
            )
        except GroundworkersError as exc:
            return exc.to_dict()

    @server.tool("concept_associations", toolsets=(Toolset.GRAPH,))
    def concept_associations(
        concept_id: int,
        direction: str = "out",
        predicate_subkinds: list[str] | None = None,
        active_only: bool = True,
        limit: Annotated[int, Field(ge=1, le=200, description="Maximum rows per direction.")] = 50,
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

    @server.tool("concept_extended_inheritance", toolsets=(Toolset.GRAPH,))
    def concept_extended_inheritance(
        concept_id: int,
        direction: str = "out",
        predicate_subkinds: list[str] | None = None,
        active_only: bool = True,
        limit: Annotated[int, Field(ge=1, le=200, description="Maximum rows per direction.")] = 50,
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

    @server.tool("concept_map_to_standard", toolsets=(Toolset.MAPPING_ADVANCED,))
    def concept_map_to_standard(
        vocabulary_id: Annotated[
            str, Field(description="Exact vocabulary_id of the code.")
        ],
        concept_code: Annotated[str, Field(description="The source code.")],
    ) -> dict[str, Any]:
        """Resolve a vocabulary/code pair into `standard_concepts` (`Maps to`),
        `value_concepts` (`Maps to value`/`Maps to unit`) and `other_links` (other identity
        edges, not mappings). For concept IDs, use concept_navigate_to_standard; for values
        alone, use concept_map_to_value."""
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
            return graph_service.map_to_standard(vocabulary_id, concept_code)
        except GroundworkersError as exc:
            return exc.to_dict()
