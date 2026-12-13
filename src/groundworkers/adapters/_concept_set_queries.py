"""SQL for resolving concept-set expressions over stored ancestry.

The set arithmetic (included members minus excluded members) runs in the
database, so a broad expansion returns its exact total and a bounded first page
instead of loading every descendant into the server.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from omop_alchemy.cdm.model.vocabulary import Concept, Concept_Ancestor
from sqlalchemy import Select, except_, func, or_, select, union

#: One expression entry: a base concept and whether its descendants are included.
ConceptSetEntry = tuple[int, bool]


@dataclass(frozen=True)
class ConceptSetMembers:
    """Exact totals and the first concept IDs of a resolved concept set."""

    resolved_ids: list[int]
    resolved_total: int
    excluded_ids: list[int]
    excluded_total: int
    outside_domain: list[tuple[int, str, str | None]]
    outside_domain_total: int
    kept_bases: frozenset[int]


def _validated(entries: Sequence[ConceptSetEntry]) -> list[ConceptSetEntry]:
    checked = list(dict.fromkeys(entries))
    if any(type(cid) is not int or cid <= 0 for cid, _ in checked):
        raise ValueError("concept set entries must use positive concept IDs")
    return checked


def q_member_ids(entries: Sequence[ConceptSetEntry]) -> Select:
    """Select each base concept, plus the stored descendants of expanded bases."""
    checked = _validated(entries)
    if not checked:
        raise ValueError("concept set entries must not be empty")
    bases = [cid for cid, _ in checked]
    expanded = [cid for cid, descendants in checked if descendants]
    direct = select(Concept.concept_id.label("concept_id")).where(
        Concept.concept_id.in_(bases)
    )
    if not expanded:
        return direct
    descendants = select(
        Concept_Ancestor.descendant_concept_id.label("concept_id")
    ).where(Concept_Ancestor.ancestor_concept_id.in_(expanded))
    members = union(direct, descendants).subquery()
    return select(members.c.concept_id)


def q_scoped_member_ids(
    entries: Sequence[ConceptSetEntry], domain_id: str | None
) -> Select:
    """Select concept-set members present in ``concept``, in one domain when given.

    The join drops ancestry rows whose concept was removed from the vocabulary.
    """
    members = q_member_ids(entries).subquery()
    statement = select(members.c.concept_id).join(
        Concept, Concept.concept_id == members.c.concept_id
    )
    if domain_id is None:
        return statement
    return statement.where(Concept.domain_id == domain_id)


def q_outside_domain(entries: Sequence[ConceptSetEntry], domain_id: str) -> Select:
    """Select members whose domain differs from the requested one."""
    members = q_member_ids(entries).subquery()
    return (
        select(Concept.concept_id, Concept.concept_name, Concept.domain_id)
        .join(members, members.c.concept_id == Concept.concept_id)
        .where(or_(Concept.domain_id != domain_id, Concept.domain_id.is_(None)))
    )


def q_kept_bases(entries: Sequence[ConceptSetEntry], domain_id: str) -> Select:
    """Select bases that contribute at least one member in the domain."""
    checked = _validated(entries)
    bases = [cid for cid, _ in checked]
    expanded = [cid for cid, descendants in checked if descendants]
    direct = select(Concept.concept_id.label("base_id")).where(
        Concept.concept_id.in_(bases), Concept.domain_id == domain_id
    )
    if not expanded:
        return direct
    via_descendant = (
        select(Concept_Ancestor.ancestor_concept_id.label("base_id"))
        .join(Concept, Concept.concept_id == Concept_Ancestor.descendant_concept_id)
        .where(
            Concept_Ancestor.ancestor_concept_id.in_(expanded),
            Concept.domain_id == domain_id,
        )
    )
    kept = union(direct, via_descendant).subquery()
    return select(kept.c.base_id)


def q_count(statement: Select) -> Select:
    return select(func.count()).select_from(statement.subquery())


def q_first_ids(statement: Select, limit: int) -> Select:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    ids = statement.subquery()
    column = ids.c[0]
    return select(column).order_by(column).limit(limit)


def q_resolved_ids(
    included: Sequence[ConceptSetEntry],
    excluded: Sequence[ConceptSetEntry],
    domain_id: str | None,
) -> Select:
    """Select included members minus excluded members."""
    kept = q_scoped_member_ids(included, domain_id)
    if not excluded:
        return kept
    difference = except_(kept, q_scoped_member_ids(excluded, domain_id)).subquery()
    return select(difference.c.concept_id)
