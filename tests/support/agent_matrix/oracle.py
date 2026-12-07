from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from omop_alchemy.cdm.model.vocabulary import (
    Concept,
    Concept_Ancestor,
    Concept_Relationship,
    Vocabulary,
)
from sqlalchemy import exists, func, select
from sqlalchemy.engine import Connection


@contextmanager
def vocabulary_connection(config_path: Path) -> Generator[Connection, None, None]:
    from groundworkers._env import load_environment
    from groundworkers.bootstrap import build_app_config

    load_environment()
    config = build_app_config(config_path=config_path)
    try:
        with config.cdm_vocab_engine.connect() as db:
            yield db
    finally:
        for engine in {config.cdm_engine, config.cdm_vocab_engine}:
            engine.dispose()


def vocabulary_release(db: Connection) -> str:
    release = db.execute(
        select(Vocabulary.vocabulary_version).where(Vocabulary.vocabulary_id == "None")
    ).scalar_one()
    if not release:
        raise ValueError("the OMOP vocabulary version is empty")
    return release


def standard_concept(db: Connection, selector: dict[str, str]) -> int:
    return db.execute(
        select(Concept.concept_id).where(
            Concept.invalid_reason.is_(None),
            Concept.standard_concept == "S",
            Concept.concept_name == selector["name"],
            Concept.vocabulary_id == selector["vocabulary"],
        )
    ).scalar_one()


def standard_mappings(vocabulary: str):
    source, target = Concept.__table__.alias("source"), Concept.__table__.alias("target")
    rel = Concept_Relationship
    statement = (
        select(source.c.concept_id, target.c.concept_id)
        .select_from(source)
        .join(rel, source.c.concept_id == rel.concept_id_1)
        .join(target, target.c.concept_id == rel.concept_id_2)
        .where(
            source.c.vocabulary_id == vocabulary,
            source.c.invalid_reason.is_(None),
            rel.invalid_reason.is_(None),
            rel.relationship_id == "Maps to",
            target.c.invalid_reason.is_(None),
            target.c.standard_concept == "S",
        )
    )
    return source, statement


def ancestry(db: Connection, ancestor: int, descendant: int) -> bool:
    edge = Concept_Ancestor
    return bool(db.scalar(select(
        select(edge.ancestor_concept_id)
        .where(
            edge.ancestor_concept_id == ancestor,
            edge.descendant_concept_id == descendant,
            edge.min_levels_of_separation > 0,
        )
        .exists()
    )))


def children(db: Connection, ancestor: int) -> list[int]:
    edge = Concept_Ancestor
    return list(db.scalars(
        select(Concept.concept_id)
        .join(edge, edge.descendant_concept_id == Concept.concept_id)
        .where(
            edge.ancestor_concept_id == ancestor,
            edge.min_levels_of_separation == 1,
            Concept.invalid_reason.is_(None),
            Concept.standard_concept == "S",
        )
    ))


def descendants(db: Connection, ancestor: int) -> list[int]:
    """The ancestor and every valid standard concept below it."""
    edge = Concept_Ancestor
    return list(db.scalars(
        select(Concept.concept_id)
        .join(edge, edge.descendant_concept_id == Concept.concept_id)
        .where(
            edge.ancestor_concept_id == ancestor,
            Concept.invalid_reason.is_(None),
            Concept.standard_concept == "S",
        )
    ))


def compute_answer(db: Connection, query: dict[str, Any]) -> dict[str, Any]:
    ids: list[int] = []
    answer: bool | int | None = None
    status = "ok"
    match query["op"]:
        case "exact":
            ids = [standard_concept(db, query["target"])]
        case "named_set" | "ambiguity":
            ids = [standard_concept(db, target) for target in query["targets"]]
            if query["op"] == "ambiguity":
                if len(set(ids)) < 2:
                    raise ValueError("ambiguity requires distinct eligible concepts")
                status = "ambiguous"
        case "mapping" | "mapping_count":
            source, stmt = standard_mappings(query["vocabulary"])
            if query["op"] == "mapping":
                ids = [target for _, target in db.execute(
                    stmt.where(source.c.concept_code == query["code"])
                )]
                if not ids:
                    status = "no_match"
            else:
                matching = stmt.where(source.c.concept_code.startswith(query["prefix"])).subquery()
                answer = db.scalar(select(func.count(matching.c.concept_id.distinct())))
        case "ancestry" | "constrained":
            target = standard_concept(db, query["target"])
            parent = standard_concept(db, query["parent"])
            is_descendant = ancestry(db, parent, target)
            if query["op"] == "ancestry":
                answer = is_descendant
            elif is_descendant:
                ids = [target]
            else:
                status = "no_match"
        case "children":
            ids = children(db, standard_concept(db, query["parent"]))
        case "descendants":
            ids = descendants(db, standard_concept(db, query["target"]))
        case op:
            raise ValueError(f"unknown oracle operation {op!r}")
    return {"status": status, "concept_ids": sorted(set(ids)), "answer": answer}


def validate_answer(case: dict[str, Any], value: dict[str, Any]) -> None:
    kind = case["answer"]
    status = value["status"]
    if kind == "status":
        valid = status in {"ambiguous", "no_match"}
    elif status != "ok":
        valid = False
    elif kind == "concept":
        valid = len(value["concept_ids"]) == 1
    elif kind == "set":
        valid = True
    else:
        valid = (kind == "boolean" and type(value["answer"]) is bool) or (
            kind == "count" and type(value["answer"]) is int
        )
    if not valid:
        raise ValueError(f"{case['id']}: oracle result does not match answer type {kind!r}: {value}")


def required_vocabularies(case: dict[str, Any]) -> set[str]:
    """Vocabularies a scenario's answer depends on: those its oracle query names, plus
    any listed under ``requires_vocabularies``."""
    query = case["oracle"]
    selectors = [query[key] for key in ("target", "parent") if key in query]
    selectors += query.get("targets", [])
    needed = {selector["vocabulary"] for selector in selectors}
    if "vocabulary" in query:
        needed.add(query["vocabulary"])
    return needed | set(case.get("requires_vocabularies", []))


def loaded_vocabularies(db: Connection, names: set[str]) -> set[str]:
    """The named vocabularies that have at least one concept in the database."""
    return {
        name for name in names
        if db.scalar(select(exists().where(Concept.vocabulary_id == name)))
    }


def partition_by_vocabulary(
    cases: list[dict[str, Any]], loaded: set[str]
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Split scenarios into those that can run and, by ID, the vocabularies the rest lack."""
    runnable, skipped = [], {}
    for case in cases:
        missing = sorted(required_vocabularies(case) - loaded)
        if missing:
            skipped[case["id"]] = missing
        else:
            runnable.append(case)
    return runnable, skipped


def build_oracle(config_path: Path, cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the answer to every scenario whose vocabularies are loaded.

    Scenarios that need a vocabulary the database lacks are listed under ``skipped``.
    """
    with vocabulary_connection(config_path) as db, db.begin():
        release = vocabulary_release(db)
        needed = set().union(*(required_vocabularies(case) for case in cases))
        cases, skipped = partition_by_vocabulary(cases, loaded_vocabularies(db, needed))
        if not cases:
            raise ValueError("no scenario has all of its vocabularies loaded")
        answers = {}
        for case in cases:
            try:
                value = compute_answer(db, case["oracle"])
                validate_answer(case, value)
            except Exception as exc:
                raise ValueError(f"could not compute oracle for {case['id']}: {exc}") from exc
            answers[case["id"]] = value
    return {"vocabulary_release": release, "answers": answers, "skipped": skipped}
