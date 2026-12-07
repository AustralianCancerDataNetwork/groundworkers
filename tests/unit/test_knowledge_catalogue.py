from pathlib import Path

import pytest

from groundworkers.base.server import GroundworkersMCPServer
from groundworkers.services.knowledge.catalogue import KnowledgeCatalogue
from groundworkers.services.knowledge.models import PackApplicability
from groundworkers.tools.knowledge_tools import register_knowledge_tools


def _write_pack(
    root: Path, layer: str, name: str, manifest_yaml: str, *, guidance=None, rules=None
) -> None:
    pack_dir = root / layer / name
    pack_dir.mkdir(parents=True)
    (pack_dir / "manifest.yaml").write_text(manifest_yaml, encoding="utf-8")
    if guidance is not None:
        (pack_dir / "guidance.md").write_text(guidance, encoding="utf-8")
    if rules is not None:
        (pack_dir / "rules.yaml").write_text(rules, encoding="utf-8")


def _build_packs(root: Path) -> None:
    _write_pack(
        root,
        "core",
        "standard-concept-preference",
        'name: standard-concept-preference\nlayer: core\nversion: "1.0"\n'
        "shareability: public\nscope_summary: Prefer standard concepts.\n"
        "mechanisms:\n  - post-filter\napplicability:\n  always: true\n",
        guidance="# Standard Concept Selection\n\nUse standard_concept = 'S'.\n",
        rules="standard_concept_required:\n  reject_if: standard_concept != 'S'\n",
    )
    _write_pack(
        root,
        "source",
        "redcap-v1",
        'name: redcap-v1\nlayer: source\nversion: "1.0"\n'
        "shareability: public\nscope_summary: REDCap structural knowledge.\n"
        "mechanisms:\n  - context-inject\napplicability:\n  source_system: redcap\n",
    )
    _write_pack(
        root,
        "specialisation",
        "drug-pack",
        'name: drug-pack\nlayer: specialisation\nversion: "1.0"\n'
        "shareability: public\nscope_summary: Drug granularity.\n"
        "mechanisms:\n  - context-inject\napplicability:\n  domains:\n    - Drug\n",
    )


# ---------------------------------------------------------------------------
# Discovery / query
# ---------------------------------------------------------------------------


def test_catalogue_discovers_all_packs(tmp_path):
    _build_packs(tmp_path)
    catalogue = KnowledgeCatalogue(tmp_path)

    names = {m.name for m in catalogue.all()}

    assert names == {"standard-concept-preference", "redcap-v1", "drug-pack"}


def test_query_filters_by_source_system_but_always_keeps_core(tmp_path):
    _build_packs(tmp_path)
    catalogue = KnowledgeCatalogue(tmp_path)

    names = {m.name for m in catalogue.query(source_system="redcap")}

    # always=True core pack is included; redcap source pack matches; drug pack
    # (domains constraint, no domains supplied) is not filtered out on that axis.
    assert "standard-concept-preference" in names
    assert "redcap-v1" in names


def test_query_excludes_non_matching_source_system(tmp_path):
    _build_packs(tmp_path)
    catalogue = KnowledgeCatalogue(tmp_path)

    names = {m.name for m in catalogue.query(source_system="qualtrics")}

    assert "redcap-v1" not in names
    assert "standard-concept-preference" in names  # always=True


# ---------------------------------------------------------------------------
# matches() — regression coverage for the collapsed logic
# ---------------------------------------------------------------------------


def test_matches_always_true_ignores_all_context():
    app = PackApplicability(always=True, source_system="redcap")
    assert app.matches(source_system="qualtrics") is True


def test_matches_source_system_excludes_on_mismatch_includes_on_match_and_discovery():
    app = PackApplicability(source_system="redcap")
    assert app.matches(source_system="redcap") is True
    assert app.matches(source_system="qualtrics") is False
    assert app.matches() is True  # discovery mode: no context on the constrained axis


def test_matches_domains_any_overlap():
    app = PackApplicability(domains=["Drug", "Measurement"])
    assert app.matches(domains=["Drug"]) is True
    assert app.matches(domains=["Condition"]) is False
    assert app.matches(domains=None) is True


def test_matches_section_name_patterns_regex():
    app = PackApplicability(section_name_patterns=[r"phq-?9"])
    assert app.matches(section_names=["PHQ9 total"]) is True
    assert app.matches(section_names=["Demographics"]) is False


# ---------------------------------------------------------------------------
# get_pack — content serving (the finished feature)
# ---------------------------------------------------------------------------


def test_get_pack_serves_guidance_text_and_parsed_rules(tmp_path):
    _build_packs(tmp_path)
    catalogue = KnowledgeCatalogue(tmp_path)

    content = catalogue.get_pack("standard-concept-preference")

    assert content is not None
    assert content.manifest.name == "standard-concept-preference"
    assert "Standard Concept Selection" in content.guidance
    assert content.rules == {
        "standard_concept_required": {"reject_if": "standard_concept != 'S'"}
    }
    assert content.examples is None  # no examples.yaml present


def test_measurement_pack_applies_only_to_measurement_domain():
    catalogue = KnowledgeCatalogue.with_bundled()

    measurement_names = {
        manifest.name for manifest in catalogue.query(domains=["Measurement"])
    }
    drug_names = {manifest.name for manifest in catalogue.query(domains=["Drug"])}
    condition_names = {
        manifest.name for manifest in catalogue.query(domains=["Condition"])
    }

    name = "measurement-concept-granularity"
    assert name in measurement_names
    assert name not in drug_names
    assert name not in condition_names


def test_measurement_granularity_pack_loads_rules_without_vocabulary_ranking():
    catalogue = KnowledgeCatalogue.with_bundled()

    content = catalogue.get_pack("measurement-concept-granularity")

    assert content is not None
    assert content.guidance
    assert {
        "core_rule",
        "precision",
        "vocabulary_preference",
        "blood_specimen_systems",
        "search_steps",
        "no_exact_match",
        "sources",
    } <= content.rules.keys()
    assert content.rules["vocabulary_preference"]["rule"] == "none"


def test_measurement_pack_references_and_license_resolve():
    catalogue = KnowledgeCatalogue.with_bundled()

    content = catalogue.get_pack("measurement-concept-granularity")
    assert content is not None
    discovered_names = {manifest.name for manifest in catalogue.all()}

    assert set(content.manifest.see_also) <= discovered_names
    assert "LOINC is copyright © Regenstrief Institute, Inc." in content.guidance


def test_get_pack_missing_files_leave_none(tmp_path):
    _build_packs(tmp_path)
    catalogue = KnowledgeCatalogue(tmp_path)

    content = catalogue.get_pack("redcap-v1")

    assert content is not None
    assert content.guidance is None
    assert content.rules is None


def test_get_pack_unknown_returns_none(tmp_path):
    _build_packs(tmp_path)
    catalogue = KnowledgeCatalogue(tmp_path)

    assert catalogue.get_pack("does-not-exist") is None


# ---------------------------------------------------------------------------
# Tool surface
# ---------------------------------------------------------------------------


def test_knowledge_pack_tool_returns_content(tmp_path):
    _build_packs(tmp_path)
    server = GroundworkersMCPServer("test")
    assert (
        register_knowledge_tools(server, KnowledgeCatalogue.with_bundled([tmp_path]))
        is True
    )

    result = server.call("knowledge_pack", "standard-concept-preference")

    assert result["name"] == "standard-concept-preference"
    assert "Standard Concept Selection" in result["guidance"]
    assert (
        result["rules"]["standard_concept_required"]["reject_if"]
        == "standard_concept != 'S'"
    )
    assert "guidance.md" in result["files_present"]


def test_knowledge_catalogue_tool_rejects_unknown_layer(tmp_path):
    _build_packs(tmp_path)
    server = GroundworkersMCPServer("test")
    register_knowledge_tools(server, KnowledgeCatalogue.with_bundled([tmp_path]))

    result = server.call("knowledge_catalogue", layer="unknown")

    assert result["error"] is True
    assert result["code"] == "INVALID_INPUT"
    assert result["message"] == (
        "layer must be one of: core, specialisation, source, localisation"
    )
    assert result["retryable"] is False


def test_knowledge_pack_tool_not_found(tmp_path):
    _build_packs(tmp_path)
    server = GroundworkersMCPServer("test")
    register_knowledge_tools(server, KnowledgeCatalogue.with_bundled([tmp_path]))

    result = server.call("knowledge_pack", "nope")

    assert result["error"] is True
    assert result["code"] == "NOT_FOUND"


@pytest.mark.parametrize("has_missing_root", [False, True])
def test_register_knowledge_tools_uses_default_baseline_root(
    tmp_path, has_missing_root
):
    server = GroundworkersMCPServer("test")
    roots = [tmp_path / "missing"] if has_missing_root else []

    assert (
        register_knowledge_tools(server, KnowledgeCatalogue.with_bundled(roots)) is True
    )
    assert "knowledge_pack" in server.list_tools()
    assert "knowledge://catalogue" in server.list_resources()


def test_register_knowledge_tools_keeps_bundled_baseline_when_configured_root_is_added(
    tmp_path,
):
    _write_pack(
        tmp_path,
        "localisation",
        "site-local-pack",
        'name: site-local-pack\nlayer: localisation\nversion: "1.0"\n'
        "shareability: local\nscope_summary: Site-local guidance.\n"
        "mechanisms:\n  - context-inject\napplicability:\n  always: true\n",
    )
    server = GroundworkersMCPServer("test")

    assert (
        register_knowledge_tools(server, KnowledgeCatalogue.with_bundled([tmp_path]))
        is True
    )

    result = server.call("knowledge_catalogue")
    names = {pack["name"] for pack in result["packs"]}
    assert "standard-concept-preference" in names
    assert "site-local-pack" in names
