from __future__ import annotations

import logging
import re
import threading
import time
import unicodedata
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any, Literal

from oa_configurator import Role, physical_schema_of
from omop_alchemy.cdm.model.flags import normalised_flag_expr
from omop_alchemy.cdm.model.vocabulary import (
    Concept,
    Concept_Ancestor,
    Concept_Relationship,
    Concept_Synonym,
    Domain,
    Relationship,
)
from omop_alchemy.cdm.query import ConceptFilter
from sqlalchemy import Row, Select, func, or_, select
from sqlalchemy import column as sa_col
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import aliased

from groundworkers.adapters.cdm import CDMAdapter
from groundworkers.base.concept_payload import serialise_concept_view
from groundworkers.base.domain_names import DomainNameResolver
from groundworkers.base.errors import (
    GroundworkersError,
    is_query_canceled,
    query_timeout_error,
)
from groundworkers.base.lazy import LazyValue
from groundworkers.base.relationships import (
    MAPS_TO_IDS,
    MAPS_TO_UNIT_IDS,
    MAPS_TO_VALUE_IDS,
)
from groundworkers.base.sql import (
    NormalizationProfile,
    normalization_match_expression,
)

logger = logging.getLogger(__name__)
NORMALIZED_SEARCH_TIMEOUT_MS = 15_000
StandardConceptSelection = Literal["S", "C", "non_standard", "any"]


def _descendants_of(parent_ids: Sequence[int]) -> Select[tuple[int]]:
    return select(Concept_Ancestor.descendant_concept_id).where(
        Concept_Ancestor.ancestor_concept_id.in_(parent_ids)
    )


@dataclass(frozen=True)
class VocabularyConceptFacts:
    """Facts about a concept as it appears in the configured vocabulary."""

    domain_id: str
    is_active: bool
    is_standard: bool


@dataclass
class VocabularyTerm:
    """A vocabulary concept and its recorded synonyms."""

    concept: dict[str, Any]
    synonyms: tuple[str, ...]


@dataclass
class VocabularyMatch:
    """The best lexical step and the terms it matched within a bounded set."""

    step: str | None
    matched_terms: list[VocabularyTerm]
    eligible_terms: list[VocabularyTerm]


_ACTIVE_HAS_ANSWER = (
    Concept_Relationship.relationship_id == "Has Answer"
) & Concept_Relationship.is_valid_expr()

_NORMALIZED_INDEX_CACHE: dict[tuple[object, str, str], tuple[bool, float]] = {}
_NORMALIZED_INDEX_CACHE_LOCK = threading.Lock()
_NORMALIZED_INDEX_NEGATIVE_TTL = 60.0

# Keep this service focused on vocabulary queries. Reuse an omop-graph primitive
# when it already provides the required operation; higher-level policy belongs in
# a domain service.

# ---------------------------------------------------------------------------
# Return types
# ---------------------------------------------------------------------------


@dataclass
class ConceptMatch:
    """A single candidate returned by search_exact, search_normalized, or search_fulltext."""

    #: Shared concept payload from ``base.concept_payload``, so search results
    #: report the same flags as every other concept-returning tool. Previously a
    #: parallel field list carrying ``standard_concept`` and raw
    #: ``invalid_reason`` but no ``classification_concept``, which meant search
    #: could not distinguish a classification concept from an unflagged one.
    concept: dict[str, Any]
    match_source: str  # "name" | "synonym"
    matched_synonym: str | None = None
    ts_rank: float | None = None

    @property
    def concept_id(self) -> int:
        """Convenience accessor; the identifier is carried in ``concept``."""
        return int(self.concept["concept_id"])

    @property
    def concept_name(self) -> str:
        return self.concept["concept_name"]


@dataclass
class MappedConcept:
    """A concept reached from a source concept, plus the edge that reached it.

    ``concept`` is a payload from ``base.concept_payload``, not a parallel field
    list. This used to be five hand-listed identity fields, which meant mapping
    results silently lacked ``concept_code``, ``is_active`` and
    ``classification_concept`` — the flags every other concept payload reports.
    Composing the shared payload means an upstream field reaches these results
    without editing anything here.
    """

    concept: dict[str, Any]
    #: ``"Maps to"``, ``"Maps to value"``, or the sentinel ``"self"`` when the
    #: source concept was already standard and maps to itself.
    relationship_id: str


@dataclass
class ConceptMappingResult:
    """Relationship-driven mapping result for a single source concept_id.

    One shape for every navigation. ``navigate_to_standard`` and
    ``navigate_to_value`` previously returned two dataclasses that were
    field-for-field identical apart from whether the list was called
    ``standard_concepts`` or ``related_concepts``; the distinction lives at the
    wire boundary instead, where it carries meaning for the caller.
    """

    source_concept_id: int
    source_concept_name: str
    #: Strict and disjoint, as everywhere else: 'S' and 'C' respectively. A
    #: single boolean could not express standard / classification / neither.
    source_standard_concept: bool
    source_classification_concept: bool
    targets: list[MappedConcept] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class VocabService:
    """Direct Python API for OMOP vocabulary search and concept navigation.

    Exposes raw quality signals (ts_rank, standard_concept flag) so callers
    can apply their own quality thresholds and decide whether to navigate
    non-standard results to their standard equivalents.

    Raises GroundworkersError for database or query errors.
    Raises ValueError for invalid arguments.
    """

    IDENTITY_RELATIONSHIP_IDS = MAPS_TO_IDS
    VALUE_RELATIONSHIP_IDS = MAPS_TO_VALUE_IDS
    UNIT_RELATIONSHIP_IDS = MAPS_TO_UNIT_IDS

    def __init__(self, cdm: CDMAdapter) -> None:
        self._cdm = cdm
        self._domain_names = DomainNameResolver(cdm.vocab_engine)
        self._fts_sidecars = LazyValue(self._read_fts_sidecars)

    def concept_facts(
        self, concept_ids: Collection[int]
    ) -> dict[int, VocabularyConceptFacts]:
        """Read domain and validity flags for specific IDs. Missing IDs are omitted."""
        if not concept_ids:
            return {}
        rows = self._read_vocabulary(
            select(
                Concept.concept_id,
                Concept.domain_id,
                Concept.is_valid_expr(),
                Concept.is_standard_expr(),
            ).where(Concept.concept_id.in_(tuple(concept_ids)))
        )
        return {
            concept_id: VocabularyConceptFacts(domain_id, active, standard)
            for concept_id, domain_id, active, standard in rows
        }

    def descendant_concept_ids(
        self, concept_ids: Collection[int], parent_ids: Sequence[int]
    ) -> set[int]:
        """Return candidate IDs under any parent, including recorded self-ancestry."""
        if not concept_ids or not parent_ids:
            return set()
        rows = self._read_vocabulary(
            select(Concept.concept_id).where(
                Concept.concept_id.in_(tuple(concept_ids)),
                Concept.concept_id.in_(_descendants_of(parent_ids)),
            )
        )
        return {concept_id for (concept_id,) in rows}

    def reverse_relationship_concept_id(self, concept_id: int) -> int | None:
        """Look up the reverse vocabulary relationship by its concept ID."""
        reverse = aliased(Relationship)
        rows = self._read_vocabulary(
            select(reverse.relationship_concept_id)
            .select_from(Relationship)
            .join(
                reverse, Relationship.reverse_relationship_id == reverse.relationship_id
            )
            .where(Relationship.relationship_concept_id == concept_id)
            .limit(1)
        )
        return rows[0][0] if rows else None

    def domain_concept_id(self, domain_id: str) -> int | None:
        """Look up the concept ID of a vocabulary domain."""
        rows = self._read_vocabulary(
            select(Domain.domain_concept_id).where(Domain.domain_id == domain_id)
        )
        return rows[0][0] if rows else None

    def answer_concept_ids(self, question_concept_id: int) -> frozenset[int]:
        """Read all targets of active outbound Has Answer relationships."""
        rows = self._read_vocabulary(
            select(Concept_Relationship.concept_id_2).where(
                Concept_Relationship.concept_id_1 == question_concept_id,
                _ACTIVE_HAS_ANSWER,
            )
        )
        return frozenset(target for (target,) in rows)

    def question_answer_concept_ids(self, question_concept_id: int) -> frozenset[int] | None:
        """Read answer IDs and distinguish an unknown or inactive question in one query."""
        rows = self._read_vocabulary(
            select(Concept_Relationship.concept_id_2)
            .select_from(Concept)
            .outerjoin(
                Concept_Relationship,
                (Concept.concept_id == Concept_Relationship.concept_id_1)
                & _ACTIVE_HAS_ANSWER,
            )
            .where(Concept.concept_id == question_concept_id, Concept.is_valid_expr())
        )
        if not rows:
            return None
        return frozenset(target for (target,) in rows if target is not None)

    def terms_by_id(self, filters: ConceptFilter) -> list[VocabularyTerm]:
        """Read a bounded set of concept terms and synonyms, ordered by concept ID."""
        if not filters.concept_ids:
            return []
        # A filter limit applies to concepts, while this query joins synonym rows.
        concepts = filters.apply(
            select(
                Concept.concept_id,
                Concept.concept_name,
                Concept.concept_code,
                Concept.vocabulary_id,
                Concept.domain_id,
                Concept.concept_class_id,
                Concept.is_standard_expr().label("standard_concept"),
                Concept.is_classification_expr().label("classification_concept"),
                Concept.is_valid_expr().label("is_active"),
            ).order_by(Concept.concept_id)
        ).subquery()
        rows = self._read_vocabulary(
            select(concepts, Concept_Synonym.concept_synonym_name)
            .outerjoin(Concept_Synonym, Concept_Synonym.concept_id == concepts.c.concept_id)
            .order_by(concepts.c.concept_id)
        )
        terms = []
        for _, members in groupby(rows, key=lambda row: row.concept_id):
            group = list(members)
            synonyms = tuple(row.concept_synonym_name for row in group if row.concept_synonym_name)
            terms.append(VocabularyTerm(serialise_concept_view(group[0]), synonyms))
        return terms

    def match_within(self, query: str, filters: ConceptFilter) -> VocabularyMatch:
        """Read the eligible terms once, then match the query in memory."""
        terms = self.terms_by_id(filters)
        query = query.strip()
        if not query or not terms:
            return VocabularyMatch(None, [], terms)

        matched = [term for term in terms if query == term.concept["concept_code"]]
        if matched:
            return VocabularyMatch("code", matched, terms)
        folded = query.casefold()
        matched = [
            term for term in terms if folded == term.concept["concept_name"].casefold()
        ]
        if matched:
            return VocabularyMatch("name", matched, terms)
        matched = [
            term
            for term in terms
            if any(folded == text.casefold() for text in term.synonyms)
        ]
        if matched:
            return VocabularyMatch("synonym", matched, terms)

        normalized = normalize_label_for_matching(query)
        if not normalized:
            return VocabularyMatch(None, [], terms)
        matched = [
            term
            for term in terms
            if any(
                normalized == normalize_label_for_matching(text)
                for text in (term.concept["concept_name"], *term.synonyms)
            )
        ]
        return VocabularyMatch("normalized" if matched else None, matched, terms)

    def _read_vocabulary(self, statement: Select[Any]) -> Sequence[Row[Any]]:
        try:
            with self._cdm.session() as session:
                return session.execute(statement).all()
        except SQLAlchemyError as exc:
            raise GroundworkersError(
                "QUERY_ERROR", f"Vocabulary lookup failed with {type(exc).__name__}."
            ) from exc

    # ------------------------------------------------------------------
    # FTS sidecar detection
    # ------------------------------------------------------------------

    def _read_fts_sidecars(self) -> tuple[bool, bool] | None:
        """Detect and cache tsvector sidecar column presence (runs once).

        Reflection ignores ``schema_translate_map``, so the schema has to be
        supplied explicitly or this looks in the connection's default schema
        while every query in this service reads the configured one. Getting that
        wrong reports full-text as unavailable on a deployment where it is
        installed and populated -- a silent downgrade to the slower tiers, which
        is why the failure is logged rather than absorbed.
        """
        engine = self._cdm.vocab_engine
        if engine.dialect.name == "duckdb":
            return False, False
        schema = physical_schema_of(engine, schema_tag=Role.VOCAB)
        try:
            inspector = sa_inspect(engine)
            concept_cols = {
                c["name"] for c in inspector.get_columns("concept", schema=schema)
            }
            synonym_cols = {
                c["name"]
                for c in inspector.get_columns("concept_synonym", schema=schema)
            }
            return (
                "concept_name_tsvector" in concept_cols,
                "concept_synonym_name_tsvector" in synonym_cols,
            )
        except Exception as exc:
            if is_query_canceled(exc):
                raise query_timeout_error() from exc
            # Broad except: full-text is optional, so an unreadable vocabulary
            # degrades to the other tiers rather than failing the request. Logged
            # because "no sidecar" and "could not look" are different faults and
            # only one of them is a configuration error.
            logger.warning(
                "Could not inspect vocabulary tables in schema %r for full-text "
                "sidecar columns; treating full-text as unavailable.",
                schema,
                exc_info=True,
            )
            return None

    @property
    def fts_available(self) -> bool:
        """True when the concept_name_tsvector sidecar column is present."""
        return (self._fts_sidecars.get() or (False, False))[0]

    def probe_fulltext(self) -> tuple[bool, str | None]:
        """Smoke-test PostgreSQL full-text search with a representative term.

        A sidecar column and GIN index can exist while all sidecar values are
        NULL. Requiring one real match makes that state visible to health
        reporting instead of treating schema presence as operational readiness.
        """

        if self._cdm.vocab_engine.dialect.name == "duckdb":
            return False, "PostgreSQL full-text search is unavailable on DuckDB."
        try:
            with self._cdm.session() as session:
                probe_label = session.execute(
                    select(Concept.concept_name)
                    .where(Concept.concept_name.is_not(None))
                    .where(Concept.concept_name != "")
                    .order_by(Concept.concept_id)
                    .limit(1)
                ).scalar_one_or_none()
            if not probe_label:
                return False, "No non-empty concept label is available for probing."
            results, available = self.search_fulltext(str(probe_label), limit=1)
        except GroundworkersError as exc:
            return False, exc.message
        except Exception as exc:
            if is_query_canceled(exc):
                return False, query_timeout_error().message
            return False, f"Full-text query probe failed with {type(exc).__name__}."
        if not available:
            return False, "Full-text sidecar columns are unavailable."
        if not results:
            return False, "Full-text smoke query returned no results."
        return True, None

    # ------------------------------------------------------------------
    # search_exact
    # ------------------------------------------------------------------

    def search_exact(
        self,
        query: str,
        *,
        domain: str | None = None,
        vocabulary_id: str | None = None,
        standard_only: bool = False,
        active_only: bool = False,
        include_synonyms: bool = True,
        parent_ids: list[int] | None = None,
        map_to_descendants: bool = False,
        limit: int = 20,
    ) -> list[ConceptMatch]:
        """Case-insensitive exact match against concept_name and optionally concept_synonym_name.

        standard_only defaults to False so the caller can inspect non-standard candidates
        and decide whether to navigate to their standard equivalents.

        Returns name matches before synonym matches, ordered by concept_id within
        each group. Each concept appears once.
        """
        q = query.strip()
        if not q:
            raise ValueError("query must be a non-empty string")

        results: list[ConceptMatch] = []
        seen_ids: set[int] = set()

        try:
            with self._cdm.session() as session:
                name_stmt = self._apply_concept_filters(
                    select(
                        Concept.concept_id,
                        Concept.concept_name,
                        Concept.concept_code,
                        Concept.vocabulary_id,
                        Concept.domain_id,
                        Concept.concept_class_id,
                        Concept.is_standard_expr().label("standard_concept"),
                        Concept.is_classification_expr().label(
                            "classification_concept"
                        ),
                        Concept.is_valid_expr().label("is_active"),
                    )
                    .where(func.lower(Concept.concept_name) == q.lower())
                    .order_by(Concept.concept_id),
                    domain=domain,
                    vocabulary_id=vocabulary_id,
                    standard_only=standard_only,
                    active_only=active_only,
                    parent_ids=parent_ids,
                    map_to_descendants=map_to_descendants,
                ).limit(limit)

                for row in session.execute(name_stmt).all():
                    seen_ids.add(int(row.concept_id))
                    results.append(_row_to_match(row, "name", None, None))

                if include_synonyms:
                    remaining = limit - len(results)
                    if remaining > 0:
                        matching_synonyms = (
                            select(
                                Concept_Synonym.concept_id,
                                func.min(Concept_Synonym.concept_synonym_name).label(
                                    "concept_synonym_name"
                                ),
                            )
                            .where(
                                func.lower(Concept_Synonym.concept_synonym_name)
                                == q.lower()
                            )
                            .group_by(Concept_Synonym.concept_id)
                            .subquery()
                        )
                        syn_stmt = self._apply_concept_filters(
                            select(
                                Concept.concept_id,
                                Concept.concept_name,
                                Concept.concept_code,
                                Concept.vocabulary_id,
                                Concept.domain_id,
                                Concept.concept_class_id,
                                Concept.is_standard_expr().label("standard_concept"),
                                Concept.is_classification_expr().label(
                                    "classification_concept"
                                ),
                                Concept.is_valid_expr().label("is_active"),
                                matching_synonyms.c.concept_synonym_name,
                            ).join(
                                matching_synonyms,
                                matching_synonyms.c.concept_id == Concept.concept_id,
                            ),
                            domain=domain,
                            vocabulary_id=vocabulary_id,
                            standard_only=standard_only,
                            active_only=active_only,
                            parent_ids=parent_ids,
                            map_to_descendants=map_to_descendants,
                        )

                        if seen_ids:
                            syn_stmt = syn_stmt.where(
                                Concept.concept_id.not_in(list(seen_ids))
                            )

                        for row in session.execute(
                            syn_stmt.order_by(Concept.concept_id).limit(remaining)
                        ).all():
                            results.append(
                                _row_to_match(
                                    row, "synonym", row.concept_synonym_name, None
                                )
                            )

        except GroundworkersError:
            raise
        except Exception as exc:
            raise GroundworkersError(
                "QUERY_ERROR", f"search_exact failed with {type(exc).__name__}."
            ) from exc

        return results

    # ------------------------------------------------------------------
    # search_normalized
    # ------------------------------------------------------------------

    def search_normalized(
        self,
        query: str,
        *,
        domain: str | None = None,
        vocabulary_id: str | None = None,
        standard_only: bool = False,
        active_only: bool = False,
        include_synonyms: bool = False,
        normalization_profile: str
        | NormalizationProfile = NormalizationProfile.VERBATIM,
        parent_ids: list[int] | None = None,
        map_to_descendants: bool = False,
        remove_stop_phrases: bool = True,
        limit: int = 20,
        allow_unindexed_scan: bool = False,
    ) -> list[ConceptMatch]:
        """Run normalized equality search, preserving the list return contract."""
        results, _plan = self.search_normalized_with_plan(
            query,
            domain=domain,
            vocabulary_id=vocabulary_id,
            standard_only=standard_only,
            active_only=active_only,
            include_synonyms=include_synonyms,
            normalization_profile=normalization_profile,
            parent_ids=parent_ids,
            map_to_descendants=map_to_descendants,
            remove_stop_phrases=remove_stop_phrases,
            limit=limit,
            allow_unindexed_scan=allow_unindexed_scan,
        )
        return results

    def search_normalized_with_plan(
        self,
        query: str,
        *,
        domain: str | None = None,
        vocabulary_id: str | None = None,
        standard_only: bool = False,
        active_only: bool = False,
        include_synonyms: bool = False,
        normalization_profile: str
        | NormalizationProfile = NormalizationProfile.VERBATIM,
        parent_ids: list[int] | None = None,
        map_to_descendants: bool = False,
        remove_stop_phrases: bool = True,
        limit: int = 20,
        allow_unindexed_scan: bool = False,
    ) -> tuple[list[ConceptMatch], str]:
        """Deterministic near-verbatim search after text normalization.

        Both the query and candidate text are normalized before comparison.
        Distinct from full-text search: deterministic equality, not ranked retrieval.

        Filters are optional when the normalized-key index exists. Without it,
        pass a domain, vocabulary_id, or parent_ids to allow a bounded-time scan.
        Pass ``allow_unindexed_scan=True`` to explicitly allow an unscoped scan.
        """
        normalized_query, _steps = normalize_text_for_matching(
            query,
            profile=normalization_profile,
            remove_stop_phrases=remove_stop_phrases,
        )
        if not normalized_query:
            raise ValueError("query must be a non-empty string after normalization")

        plan = self._normalized_search_plan(
            domain=domain,
            vocabulary_id=vocabulary_id,
            parent_ids=parent_ids,
            include_synonyms=include_synonyms,
            allow_unindexed_scan=allow_unindexed_scan,
        )

        results: list[ConceptMatch] = []
        seen_ids: set[int] = set()

        try:
            name_predicate = normalization_match_expression(
                Concept.concept_name,
                normalized_query,
                profile=normalization_profile,
                remove_stop_phrases=remove_stop_phrases,
                dialect_name=self._cdm.vocab_engine.dialect.name,
            )

            with self._cdm.session() as session:
                if (
                    self._cdm.vocab_engine.dialect.name == "postgresql"
                    and plan != "unindexed_scan"
                ):
                    session.execute(
                        select(
                            func.set_config(
                                "statement_timeout",
                                str(NORMALIZED_SEARCH_TIMEOUT_MS),
                                True,
                            )
                        ),
                        bind_arguments={"mapper": Concept},
                    )
                name_stmt = self._apply_concept_filters(
                    select(
                        Concept.concept_id,
                        Concept.concept_name,
                        Concept.concept_code,
                        Concept.vocabulary_id,
                        Concept.domain_id,
                        Concept.concept_class_id,
                        Concept.is_standard_expr().label("standard_concept"),
                        Concept.is_classification_expr().label(
                            "classification_concept"
                        ),
                        Concept.is_valid_expr().label("is_active"),
                    ).where(name_predicate),
                    domain=domain,
                    vocabulary_id=vocabulary_id,
                    standard_only=standard_only,
                    active_only=active_only,
                    parent_ids=parent_ids,
                    map_to_descendants=map_to_descendants,
                ).limit(limit)

                for row in session.execute(name_stmt).all():
                    seen_ids.add(int(row.concept_id))
                    results.append(_row_to_match(row, "name", None, None))

                if include_synonyms:
                    remaining = limit - len(results)
                    if remaining > 0:
                        syn_predicate = normalization_match_expression(
                            Concept_Synonym.concept_synonym_name,
                            normalized_query,
                            profile=normalization_profile,
                            remove_stop_phrases=remove_stop_phrases,
                            dialect_name=self._cdm.vocab_engine.dialect.name,
                        )
                        syn_stmt = self._apply_concept_filters(
                            select(
                                Concept.concept_id,
                                Concept.concept_name,
                                Concept.concept_code,
                                Concept.vocabulary_id,
                                Concept.domain_id,
                                Concept.concept_class_id,
                                Concept.is_standard_expr().label("standard_concept"),
                                Concept.is_classification_expr().label(
                                    "classification_concept"
                                ),
                                Concept.is_valid_expr().label("is_active"),
                                Concept_Synonym.concept_synonym_name,
                            )
                            .join(
                                Concept_Synonym,
                                Concept_Synonym.concept_id == Concept.concept_id,
                            )
                            .where(syn_predicate),
                            domain=domain,
                            vocabulary_id=vocabulary_id,
                            standard_only=standard_only,
                            active_only=active_only,
                            parent_ids=parent_ids,
                            map_to_descendants=map_to_descendants,
                        ).limit(remaining)

                        if seen_ids:
                            syn_stmt = syn_stmt.where(
                                Concept.concept_id.not_in(list(seen_ids))
                            )

                        for row in session.execute(syn_stmt).all():
                            results.append(
                                _row_to_match(
                                    row, "synonym", row.concept_synonym_name, None
                                )
                            )

        except GroundworkersError:
            raise
        except Exception as exc:
            if is_query_canceled(exc):
                raise GroundworkersError(
                    "QUERY_TIMEOUT",
                    f"Normalized search exceeded its "
                    f"{NORMALIZED_SEARCH_TIMEOUT_MS // 1000} second time limit. Add a domain, "
                    "vocabulary_id, or parent_ids filter, or build indexes via Setup → "
                    "Performance → normalised-name indexes.",
                ) from exc
            raise GroundworkersError(
                "QUERY_ERROR", f"search_normalized failed with {type(exc).__name__}."
            ) from exc

        return results, plan

    def _normalized_search_plan(
        self,
        *,
        domain: str | None,
        vocabulary_id: str | None,
        parent_ids: list[int] | None,
        include_synonyms: bool,
        allow_unindexed_scan: bool,
    ) -> str:
        engine = self._cdm.vocab_engine
        indexed = engine.dialect.name == "postgresql" and self._has_normalized_index(
            "concept", "concept_name"
        )
        if indexed and include_synonyms:
            indexed = self._has_normalized_index(
                "concept_synonym", "concept_synonym_name"
            )
        if indexed:
            return "indexed"
        if domain or vocabulary_id or parent_ids:
            return "scoped_scan"
        if allow_unindexed_scan:
            return "unindexed_scan"
        if engine.dialect.name == "duckdb":
            raise GroundworkersError(
                "INVALID_INPUT",
                "Normalized search on DuckDB needs a domain, vocabulary_id, or "
                "parent_ids scope. Set allow_unindexed_scan=True only to explicitly "
                "allow a full vocabulary scan.",
            )
        raise GroundworkersError(
            "INVALID_INPUT",
            "Normalized search needs an index or a scope. Build indexes via Setup → "
            "Performance → normalised-name indexes, or pass domain, vocabulary_id, "
            "or parent_ids.",
        )

    def _has_normalized_index(self, table: str, column_name: str) -> bool:
        engine = self._cdm.vocab_engine
        key = (engine, table, column_name)
        now = time.monotonic()
        with _NORMALIZED_INDEX_CACHE_LOCK:
            cached = _NORMALIZED_INDEX_CACHE.get(key)
            if cached and (cached[0] or now - cached[1] < _NORMALIZED_INDEX_NEGATIVE_TTL):
                return cached[0]
        try:
            from groundworkers.application.setup.databases import (
                normalized_index_matches,
            )

            with engine.connect() as connection:
                found = normalized_index_matches(
                    connection,
                    physical_schema_of(connection, schema_tag=Role.VOCAB),
                    table,
                    column_name,
                )
        except Exception as exc:
            logger.warning(
                "Could not check normalized-name index %s.%s; search availability is unknown.",
                table,
                column_name,
                exc_info=True,
            )
            raise GroundworkersError(
                "BACKEND_UNAVAIL",
                f"Could not check the normalized-name index for {table}.{column_name} ({type(exc).__name__}).",
            ) from exc
        with _NORMALIZED_INDEX_CACHE_LOCK:
            _NORMALIZED_INDEX_CACHE[key] = (found, now)
        return found

    # ------------------------------------------------------------------
    # search_fulltext
    # ------------------------------------------------------------------

    def search_fulltext(
        self,
        query: str,
        *,
        domain: str | None = None,
        vocabulary_id: str | None = None,
        standard_only: bool = False,
        active_only: bool = False,
        include_synonyms: bool = True,
        parent_ids: list[int] | None = None,
        map_to_descendants: bool = False,
        min_rank: float = 0.0,
        limit: int = 20,
    ) -> tuple[list[ConceptMatch], bool]:
        """PostgreSQL FTS match using the tsvector sidecar column (GIN-indexed).

        Returns (results, fts_available). When fts_available is False the sidecar
        column was not detected and results is always []; the caller should fall
        through to another search strategy.

        ts_rank is included in each result so the caller can apply its own quality
        threshold. Synonym FTS is included when the synonym sidecar column is also
        present; otherwise synonym results are silently omitted.
        """
        name_sidecar, synonym_sidecar = self._fts_sidecars.get() or (False, False)
        if not name_sidecar:
            return [], False

        q = query.strip()
        if not q:
            raise ValueError("query must be a non-empty string")

        results: list[ConceptMatch] = []
        seen_ids: set[int] = set()

        try:
            tsquery = func.plainto_tsquery("english", q)
            name_rank = func.ts_rank(sa_col("concept_name_tsvector"), tsquery)

            with self._cdm.session() as session:
                name_stmt = (
                    self._apply_concept_filters(
                        select(
                            Concept.concept_id,
                            Concept.concept_name,
                            Concept.concept_code,
                            Concept.vocabulary_id,
                            Concept.domain_id,
                            Concept.concept_class_id,
                            Concept.is_standard_expr().label("standard_concept"),
                            Concept.is_classification_expr().label(
                                "classification_concept"
                            ),
                            Concept.is_valid_expr().label("is_active"),
                            name_rank.label("ts_rank"),
                        ).where(sa_col("concept_name_tsvector").op("@@")(tsquery)),
                        domain=domain,
                        vocabulary_id=vocabulary_id,
                        standard_only=standard_only,
                        active_only=active_only,
                        parent_ids=parent_ids,
                        map_to_descendants=map_to_descendants,
                    )
                    .order_by(name_rank.desc())
                    .limit(limit)
                )

                if min_rank > 0.0:
                    name_stmt = name_stmt.where(name_rank >= min_rank)

                for row in session.execute(name_stmt).all():
                    seen_ids.add(int(row.concept_id))
                    results.append(_row_to_match(row, "name", None, float(row.ts_rank)))

                if include_synonyms and synonym_sidecar:
                    remaining = limit - len(results)
                    if remaining > 0:
                        syn_rank = func.ts_rank(
                            sa_col("concept_synonym_name_tsvector"), tsquery
                        )
                        syn_stmt = (
                            self._apply_concept_filters(
                                select(
                                    Concept.concept_id,
                                    Concept.concept_name,
                                    Concept.concept_code,
                                    Concept.vocabulary_id,
                                    Concept.domain_id,
                                    Concept.concept_class_id,
                                    Concept.is_standard_expr().label(
                                        "standard_concept"
                                    ),
                                    Concept.is_classification_expr().label(
                                        "classification_concept"
                                    ),
                                    Concept.is_valid_expr().label("is_active"),
                                    Concept_Synonym.concept_synonym_name,
                                    syn_rank.label("ts_rank"),
                                )
                                .join(
                                    Concept_Synonym,
                                    Concept_Synonym.concept_id == Concept.concept_id,
                                )
                                .where(
                                    sa_col("concept_synonym_name_tsvector").op("@@")(
                                        tsquery
                                    )
                                ),
                                domain=domain,
                                vocabulary_id=vocabulary_id,
                                standard_only=standard_only,
                                active_only=active_only,
                                parent_ids=parent_ids,
                                map_to_descendants=map_to_descendants,
                            )
                            .order_by(syn_rank.desc())
                            .limit(remaining)
                        )

                        if min_rank > 0.0:
                            syn_stmt = syn_stmt.where(syn_rank >= min_rank)
                        if seen_ids:
                            syn_stmt = syn_stmt.where(
                                Concept.concept_id.not_in(list(seen_ids))
                            )

                        for row in session.execute(syn_stmt).all():
                            results.append(
                                _row_to_match(
                                    row,
                                    "synonym",
                                    row.concept_synonym_name,
                                    float(row.ts_rank),
                                )
                            )

        except GroundworkersError:
            raise
        except Exception as exc:
            raise GroundworkersError(
                "QUERY_ERROR", f"search_fulltext failed with {type(exc).__name__}."
            ) from exc

        results.sort(key=lambda r: r.ts_rank or 0.0, reverse=True)
        return results, True

    # ------------------------------------------------------------------
    # navigate_to_standard
    # ------------------------------------------------------------------

    def navigate_to_standard(
        self, concept_ids: list[int]
    ) -> list[ConceptMappingResult]:
        """Return standard equivalents for a list of concept_ids via "Maps to" relationship edges.

        For concept_ids that are already standard: targets contains a self-mapping.
        With no outbound "Maps to" relationship: targets is empty.
        concept_ids not found in the vocabulary are silently omitted.
        """
        if not concept_ids:
            return []

        try:
            with self._cdm.session() as session:
                source_stmt = select(
                    Concept.concept_id,
                    Concept.concept_name,
                    Concept.concept_code,
                    Concept.vocabulary_id,
                    Concept.domain_id,
                    Concept.concept_class_id,
                    Concept.is_standard_expr().label("standard_concept"),
                    Concept.is_classification_expr().label("classification_concept"),
                    Concept.is_valid_expr().label("is_active"),
                ).where(Concept.concept_id.in_(concept_ids))

                source_rows = {
                    int(r.concept_id): r for r in session.execute(source_stmt).all()
                }

                non_standard_ids = [
                    cid for cid, r in source_rows.items() if not r.standard_concept
                ]

                mappings: dict[int, list[MappedConcept]] = {}
                if non_standard_ids:
                    nav_stmt = (
                        select(
                            Concept_Relationship.concept_id_1.label("source_id"),
                            Concept_Relationship.relationship_id,
                            Concept.concept_id,
                            Concept.concept_name,
                            Concept.concept_code,
                            Concept.vocabulary_id,
                            Concept.domain_id,
                            Concept.concept_class_id,
                            Concept.is_standard_expr().label("standard_concept"),
                            Concept.is_classification_expr().label(
                                "classification_concept"
                            ),
                            Concept.is_valid_expr().label("is_active"),
                        )
                        .join(
                            Concept,
                            Concept.concept_id == Concept_Relationship.concept_id_2,
                        )
                        .where(
                            Concept_Relationship.concept_id_1.in_(non_standard_ids),
                            Concept_Relationship.relationship_id.in_(
                                self.IDENTITY_RELATIONSHIP_IDS
                            ),
                            Concept_Relationship.is_valid_expr(),
                            Concept.is_standard_expr(),
                        )
                    )
                    for row in session.execute(nav_stmt).all():
                        src = int(row.source_id)
                        mappings.setdefault(src, []).append(
                            MappedConcept(
                                concept=serialise_concept_view(row, detail="flags"),
                                relationship_id=row.relationship_id,
                            )
                        )

        except GroundworkersError:
            raise
        except Exception as exc:
            raise GroundworkersError(
                "QUERY_ERROR",
                f"navigate_to_standard failed with {type(exc).__name__}.",
            ) from exc

        results: list[ConceptMappingResult] = []
        for cid in concept_ids:
            src = source_rows.get(cid)
            if src is None:
                continue
            is_standard = bool(src.standard_concept)
            if is_standard:
                targets = [
                    MappedConcept(
                        concept=serialise_concept_view(src, detail="flags"),
                        relationship_id="self",
                    )
                ]
            else:
                targets = mappings.get(cid, [])
            results.append(
                ConceptMappingResult(
                    source_concept_id=cid,
                    source_concept_name=src.concept_name,
                    source_standard_concept=is_standard,
                    source_classification_concept=bool(src.classification_concept),
                    targets=targets,
                )
            )

        return results

    def navigate_to_value(
        self, concept_ids: list[int]
    ) -> list[ConceptMappingResult]:
        """Return "Maps to value" related concepts for the given concept_ids."""
        return self._navigate_relationship(concept_ids, self.VALUE_RELATIONSHIP_IDS)

    def navigate_to_unit(
        self, concept_ids: list[int]
    ) -> list[ConceptMappingResult]:
        """Return "Maps to unit" related concepts for the given concept_ids."""
        return self._navigate_relationship(concept_ids, self.UNIT_RELATIONSHIP_IDS)

    def list_concepts(
        self,
        *,
        vocabulary_ids: Sequence[str] | None = None,
        domain_ids: Sequence[str] | None = None,
        concept_class_ids: Sequence[str] | None = None,
        standard_concept: StandardConceptSelection = "any",
        active_only: bool = True,
        limit: int,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Page concepts matching exact column filters, ordered by concept_id.

        Returns the page as ``concepts``, ``total`` (every match under the same
        filters) and ``domain_ids`` (the canonical domains applied). ``non_standard`` selects concepts that are neither
        standard nor classification. Domains are canonicalised like the search
        tools and an unknown one raises ``INVALID_INPUT``; unknown vocabulary or
        class identifiers simply match nothing.
        """
        if limit < 1 or offset < 0:
            raise ValueError("limit must be positive and offset must not be negative")
        domains = (
            tuple(dict.fromkeys(self.resolve_domain(d) or d for d in domain_ids))
            if domain_ids
            else None
        )
        concept_filter = ConceptFilter(
            domains=domains,
            vocabularies=tuple(vocabulary_ids) if vocabulary_ids else None,
            require_standard=standard_concept == "S",
            require_active=active_only,
        )

        def filtered(stmt: Select[Any]) -> Select[Any]:
            stmt = concept_filter.apply(stmt)
            if concept_class_ids:
                stmt = stmt.where(Concept.concept_class_id.in_(tuple(concept_class_ids)))
            if standard_concept == "C":
                stmt = stmt.where(Concept.is_classification_expr())
            elif standard_concept == "non_standard":
                stmt = stmt.where(
                    ~(Concept.is_standard_expr() | Concept.is_classification_expr())
                )
            return stmt

        page = filtered(
            select(
                Concept.concept_id,
                Concept.concept_name,
                Concept.domain_id,
                Concept.vocabulary_id,
                Concept.concept_class_id,
                normalised_flag_expr(Concept.standard_concept).label("standard_concept"),
                Concept.concept_code,
                normalised_flag_expr(Concept.invalid_reason).label("invalid_reason"),
            )
        )
        try:
            with self._cdm.session() as session:
                total = session.execute(
                    filtered(select(func.count()).select_from(Concept))
                ).scalar_one()
                rows = session.execute(
                    page.order_by(Concept.concept_id).limit(limit).offset(offset)
                ).all()
        except Exception as exc:
            if is_query_canceled(exc):
                raise query_timeout_error() from exc
            raise GroundworkersError(
                "QUERY_ERROR", f"list_concepts failed with {type(exc).__name__}."
            ) from exc
        return {
            "concepts": [dict(row._mapping) for row in rows],
            "total": int(total),
            "domain_ids": list(domains) if domains else None,
        }

    def resolve_domain(self, domain: str | None) -> str | None:
        """Canonicalise a requested domain, rejecting one that cannot exist.

        Mirrors ``ConceptGroundingService._resolve_domain`` so the search tools
        and the grounding tools agree on what a domain is and fail the same way.
        """
        if domain is None:
            return None
        canonical = self._domain_names.canonical(domain)
        if canonical is None:
            raise GroundworkersError(
                "INVALID_INPUT",
                self._domain_names.describe_unknown(domain),
                target="domain_id",
                hint="Loaded domain IDs: "
                + ", ".join(self._domain_names.known_domains()),
            )
        return canonical

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_concept_filters(
        self,
        stmt,
        *,
        domain: str | None,
        vocabulary_id: str | None,
        standard_only: bool,
        include_classification: bool = False,
        active_only: bool = False,
        parent_ids: list[int] | None = None,
        map_to_descendants: bool = False,
    ):
        """Apply optional vocabulary / standardness / validity / domain / parent filters.

        Standardness, validity and vocabulary are delegated to omop-alchemy's
        ``ConceptFilter`` — the package that owns those semantics — so this
        service never writes a flag comparison of its own.

        The domain is canonicalised against the CDM ``domain`` table before the
        filter is built, so a loosely-typed ``"meas value"`` reaches
        ``ConceptFilter`` as ``"Meas Value"`` and matches its case-sensitive,
        index-friendly comparison. That replaced a local ``lower()`` comparison,
        which worked but meant this service and the grounding path resolved
        domains by different rules.

        ``parent_ids`` stays local: ``ConceptFilter`` does not model ancestry,
        and should not — the join to ``concept_ancestor`` is a graph concern,
        not a flag one.
        """
        canonical_domain = self.resolve_domain(domain)
        stmt = ConceptFilter(
            domains=(canonical_domain,) if canonical_domain else None,
            vocabularies=(vocabulary_id,) if vocabulary_id else None,
            require_standard=standard_only,
            include_classification=include_classification,
            require_active=active_only,
        ).apply(stmt)
        if parent_ids:
            descendants = _descendants_of(parent_ids)
            within_scope = Concept.concept_id.in_(descendants)
            if map_to_descendants:
                source_ids = select(Concept_Relationship.concept_id_1).where(
                    Concept_Relationship.relationship_id.in_(MAPS_TO_IDS),
                    Concept_Relationship.is_valid_expr(),
                    Concept_Relationship.concept_id_2.in_(descendants),
                )
                within_scope = or_(within_scope, Concept.concept_id.in_(source_ids))
            stmt = stmt.where(within_scope)
        return stmt

    def _navigate_relationship(
        self,
        concept_ids: list[int],
        relationship_ids: frozenset[str],
    ) -> list[ConceptMappingResult]:
        if not concept_ids:
            return []

        try:
            with self._cdm.session() as session:
                source_stmt = select(
                    Concept.concept_id,
                    Concept.concept_name,
                    Concept.concept_code,
                    Concept.vocabulary_id,
                    Concept.domain_id,
                    Concept.concept_class_id,
                    Concept.is_standard_expr().label("standard_concept"),
                    Concept.is_classification_expr().label("classification_concept"),
                    Concept.is_valid_expr().label("is_active"),
                ).where(Concept.concept_id.in_(concept_ids))

                source_rows = {
                    int(r.concept_id): r for r in session.execute(source_stmt).all()
                }

                related: dict[int, list[MappedConcept]] = {}
                if source_rows:
                    rel_stmt = (
                        select(
                            Concept_Relationship.concept_id_1.label("source_id"),
                            Concept_Relationship.relationship_id,
                            Concept.concept_id,
                            Concept.concept_name,
                            Concept.concept_code,
                            Concept.vocabulary_id,
                            Concept.domain_id,
                            Concept.concept_class_id,
                            Concept.is_standard_expr().label("standard_concept"),
                            Concept.is_classification_expr().label(
                                "classification_concept"
                            ),
                            Concept.is_valid_expr().label("is_active"),
                        )
                        .join(
                            Concept,
                            Concept.concept_id == Concept_Relationship.concept_id_2,
                        )
                        .where(
                            Concept_Relationship.concept_id_1.in_(
                                list(source_rows.keys())
                            ),
                            Concept_Relationship.relationship_id.in_(relationship_ids),
                            Concept_Relationship.is_valid_expr(),
                        )
                    )
                    for row in session.execute(rel_stmt).all():
                        src = int(row.source_id)
                        related.setdefault(src, []).append(
                            MappedConcept(
                                concept=serialise_concept_view(row, detail="flags"),
                                relationship_id=row.relationship_id,
                            )
                        )

        except GroundworkersError:
            raise
        except Exception as exc:
            raise GroundworkersError(
                "QUERY_ERROR",
                f"relationship navigation failed with {type(exc).__name__}.",
            ) from exc

        results: list[ConceptMappingResult] = []
        for cid in concept_ids:
            src = source_rows.get(cid)
            if src is None:
                continue
            results.append(
                ConceptMappingResult(
                    source_concept_id=cid,
                    source_concept_name=src.concept_name,
                    source_standard_concept=bool(src.standard_concept),
                    source_classification_concept=bool(src.classification_concept),
                    targets=related.get(cid, []),
                )
            )
        return results


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def serialise_concept_match(match: ConceptMatch) -> dict:
    """Serialise a ConceptMatch to a JSON-safe dict for MCP tool responses."""
    result: dict = {
        **match.concept,
        "match_source": match.match_source,
        "matched_synonym": match.matched_synonym,
    }
    if match.ts_rank is not None:
        result["ts_rank"] = round(match.ts_rank, 6)
    return result


def serialise_concept_mapping(
    mapping: ConceptMappingResult, *, targets_key: str
) -> dict:
    """Serialise a mapping result, naming the target list for the calling tool.

    One shape internally; *targets_key* keeps the wire term meaningful —
    ``standard_concepts`` for standardization, ``related_concepts`` for the
    value and unit navigations.
    """
    return {
        "source_concept_id": mapping.source_concept_id,
        "source_concept_name": mapping.source_concept_name,
        "source_standard_concept": mapping.source_standard_concept,
        "source_classification_concept": mapping.source_classification_concept,
        targets_key: [
            {**target.concept, "relationship_id": target.relationship_id}
            for target in mapping.targets
        ],
    }


def serialise_standard_mapping(mapping: ConceptMappingResult) -> dict:
    """Serialise a standardization result for MCP tool responses."""
    return serialise_concept_mapping(mapping, targets_key="standard_concepts")


def serialise_related_concept_mapping(mapping: ConceptMappingResult) -> dict:
    """Serialise a value/unit navigation result for MCP tool responses."""
    return serialise_concept_mapping(mapping, targets_key="related_concepts")


# ---------------------------------------------------------------------------
# Text normalisation helpers
# ---------------------------------------------------------------------------

_STOP_PHRASE_RE = re.compile(r"\b(?:nos|nec|nfs|unspecified|unknown|other|w/?o|w/)\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text_for_matching(
    text: str,
    *,
    profile: str | NormalizationProfile = NormalizationProfile.VERBATIM,
    remove_stop_phrases: bool = True,
) -> tuple[str, list[str]]:
    """Normalize free text into a deterministic matching form."""
    profile = NormalizationProfile(profile)
    steps: list[str] = ["strip", "lowercase", "collapse_whitespace"]
    normalised = _WHITESPACE_RE.sub(" ", text.strip().lower())

    if remove_stop_phrases:
        normalised = _STOP_PHRASE_RE.sub(" ", normalised)
        steps.append("remove_stop_phrases")

    if profile in {"verbatim", "aggressive", "drug_name"}:
        normalised = _NON_ALNUM_RE.sub(" ", normalised)
        steps.append("strip_punctuation")

    if profile == "drug_name":
        normalised = normalised.replace(" extended release ", " ")
        normalised = normalised.replace(" modified release ", " ")
        steps.append("drug_name_cleanup")

    normalised = _WHITESPACE_RE.sub(" ", normalised).strip()
    return normalised, steps


_PUNCTUATION_BETWEEN_LETTERS = re.compile(r"(?<=[^\W\d_])(?:[^\w\s]|_)+(?=[^\W\d_])")


def _drop_internal_punctuation(match: re.Match[str]) -> str:
    separator = match[0]
    if all(unicodedata.category(char).startswith("P") for char in separator):
        return ""
    return separator


def normalize_label_for_matching(text: str) -> str:
    """Normalize a vocabulary name or synonym while retaining meaningful text.

    Compared with the default VERBATIM normalization, this keeps stop words
    such as Unknown and Other, joins words across internal punctuation, and
    preserves signs and numbers. Use it for labels and synonyms.
    """
    collapsed = " ".join(text.casefold().strip().strip(".,;:!?…").split())
    return _PUNCTUATION_BETWEEN_LETTERS.sub(_drop_internal_punctuation, collapsed)


def _row_to_match(
    row, match_source: str, matched_synonym: str | None, ts_rank: float | None
) -> ConceptMatch:
    return ConceptMatch(
        concept=serialise_concept_view(row, detail="flags"),
        match_source=match_source,
        matched_synonym=matched_synonym,
        ts_rank=ts_rank,
    )
