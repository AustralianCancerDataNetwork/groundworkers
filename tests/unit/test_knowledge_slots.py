"""Ordered roots and structured assets, using a synthetic instrument pack."""

import asyncio
import json

import pytest
import yaml

from groundworkers.app import build_application
from groundworkers.base import GroundworkersMCPServer
from groundworkers.bootstrap import build_app_config_from_stack
from groundworkers.server import create_server
from groundworkers.services.knowledge import KnowledgeCatalogue, PackSlotError
from groundworkers.tools.knowledge_tools import register_knowledge_tools
from tests.support.stack_config import build_cdm_stack

NAME = "sample-questionnaire"
INSTRUMENT = "example/questionnaire@2"
REASON = {"system": "urn:example:null-reasons", "code": "not-recorded"}
NULL_CODE = {"code": "00", "meaning": "Answer absent", "reason": REASON}
MAP = {"01": 4, "02": 2.5, "ñ": -1}
SLOT_FILES = {
    "null_codes": "null-codes.yaml",
    "code_maps": {"sample-score": "score.json"},
    "shape_presets": ["first.yaml", "second.yaml"],
}


def _pack(root, name=NAME, *, layer="source", directory=None, **fields):
    pack = root / layer / (directory or name)
    pack.mkdir(parents=True)
    manifest = {"name": name, "layer": layer, **fields}
    (pack / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return pack


@pytest.fixture
def synthetic_pack(tmp_path):
    pack = _pack(
        tmp_path / "packs",
        applicability={"source_system": "forms", "instrument": INSTRUMENT},
        slots=SLOT_FILES,
    )
    (pack / "null-codes.yaml").write_text(
        yaml.safe_dump({"answer-status": [NULL_CODE, {**NULL_CODE, "code": ""}]}),
        encoding="utf-8",
    )
    (pack / "score.json").write_text(
        json.dumps(MAP, ensure_ascii=False), encoding="utf-8"
    )
    for name in ("first", "second"):
        (pack / f"{name}.yaml").write_text(
            f"""\
shapes:
  - name: {name}
    version: "1"
    roles: [concept, value]
    rows:
      - id: measurement
        profile: measurement_numeric
        concept: {{role: concept}}
        value: {{kind: numeric, source: {{role: value}}}}
""",
            encoding="utf-8",
        )
    return pack


def _server(catalogue):
    server = GroundworkersMCPServer("knowledge-test")
    assert register_knowledge_tools(server, catalogue)
    return server


def test_slots_and_origin_are_served_in_tools_and_resource(synthetic_pack):
    root = synthetic_pack.parent.parent
    catalogue = KnowledgeCatalogue.with_bundled([root, root / "."])
    server = _server(catalogue)
    listed = server.call("knowledge_catalogue", instrument=INSTRUMENT)
    entry = next(pack for pack in listed["packs"] if pack["name"] == NAME)
    assert entry["origin"] == {
        "kind": "configured",
        "root_index": 0,
        "relative_path": f"source/{NAME}",
    }
    assert entry["declared_slots"] == ["code_maps", "null_codes", "shape_presets"]
    assert any(pack["origin"]["kind"] == "bundled" for pack in listed["packs"])
    resource = json.loads(server._resources["knowledge://catalogue"][0]())
    assert entry in resource["packs"]

    response = server.call("knowledge_pack", name=NAME, layer="source")
    assert asyncio.run(server.call_async("knowledge_pack", name=NAME, layer="source")) == response
    assert response["origin"] == entry["origin"]
    assert response["slots"]["null_codes"]["answer-status"] == [
        NULL_CODE,
        {**NULL_CODE, "code": ""},
    ]
    assert response["slots"]["code_maps"]["sample-score"]["entries"] == MAP
    assert response["slots"]["shape_presets"] == ["first.yaml", "second.yaml"]
    assert str(root) not in json.dumps(response)
    selected = catalogue.get_pack(NAME)
    assert selected.slots.shape_presets[0].path == synthetic_pack / "first.yaml"


def test_code_map_digest_matches_projection_canonical_json(synthetic_pack):
    catalogue = KnowledgeCatalogue(synthetic_pack.parent.parent)
    original = catalogue.get_pack(NAME).slots.code_maps["sample-score"]
    # SHA-256 of compact, key-sorted JSON including the escaped Unicode key.
    assert (
        original.sha256
        == "8a15f586ccb33b5127a63e07c3257128b39d4f08b42e6f4917c735f0492810ae"
    )
    assert type(original.entries["01"]) is int
    assert type(original.entries["02"]) is float
    path = synthetic_pack / "score.json"
    path.write_text(
        json.dumps(dict(reversed(list(MAP.items()))), indent=2), encoding="utf-8"
    )
    reordered = catalogue.get_pack(NAME).slots.code_maps["sample-score"]
    assert reordered.sha256 == original.sha256
    path.write_text(json.dumps({**MAP, "01": 4.0}), encoding="utf-8")
    changed = catalogue.get_pack(NAME).slots.code_maps["sample-score"]
    assert changed.sha256 != original.sha256


@pytest.mark.parametrize(
    ("query", "selected"),
    [
        ({}, True),
        ({"source_system": "forms"}, False),
        ({"domains": ["Observation"]}, False),
        ({"section_names": ["main"]}, False),
        ({"instrument": INSTRUMENT, "source_system": "forms"}, True),
        ({"instrument": INSTRUMENT, "source_system": "other"}, False),
        ({"instrument": "example/questionnaire@1", "source_system": "forms"}, False),
    ],
)
def test_instrument_selection(synthetic_pack, query, selected):
    result = _server(KnowledgeCatalogue(synthetic_pack.parent.parent)).call(
        "knowledge_catalogue", **query
    )
    assert (result["total"] == 1) is selected


def test_instrument_pack_cannot_match_always(tmp_path, caplog):
    _pack(tmp_path, applicability={"instrument": INSTRUMENT, "always": True})
    assert KnowledgeCatalogue(tmp_path).all() == []
    assert "cannot specify always" in caplog.text


def test_roots_replace_whole_packs_and_layers_disambiguate(tmp_path):
    first, later = tmp_path / "first", tmp_path / "later"
    original = _pack(
        first,
        "standard-concept-preference",
        layer="core",
        slots={"null_codes": "missing.yaml"},
    )
    (original / "guidance.md").write_text("Earlier content", encoding="utf-8")
    _pack(later, "standard-concept-preference", layer="core", version="2")
    _pack(later, "standard-concept-preference", layer="localisation", version="3")
    server = _server(KnowledgeCatalogue.with_bundled([first, later]))

    error = server.call("knowledge_pack", "standard-concept-preference")
    assert error["code"] == "INVALID_INPUT"
    assert "core, localisation" in error["message"]
    effective = server.call(
        "knowledge_pack", "standard-concept-preference", layer="core"
    )
    assert effective["origin"]["root_index"] == 1
    assert effective["version"] == "2"
    assert effective["guidance"] is None
    assert effective["slots"] == {
        "null_codes": {},
        "code_maps": {},
        "shape_presets": [],
    }
    filtered = server.call("knowledge_catalogue", include_local=False)
    assert all(entry["layer"] != "localisation" for entry in filtered["packs"])


def test_conflicting_definitions_within_later_root_block_the_earlier_pack(
    tmp_path, caplog
):
    earlier, later = tmp_path / "earlier", tmp_path / "later"
    original = _pack(earlier, version="1")
    one = _pack(later, directory="first-folder", version="2")
    two = _pack(later, directory="second-folder", version="3")
    _pack(later, "unrelated")
    catalogue = KnowledgeCatalogue([earlier, later])

    assert catalogue.get_pack(NAME) is None
    assert [manifest.name for manifest in catalogue.all()] == ["unrelated"]
    assert catalogue.get_pack("unrelated") is not None
    assert str(one / "manifest.yaml") in caplog.text
    assert str(two / "manifest.yaml") in caplog.text
    assert str(original / "manifest.yaml") in caplog.text


@pytest.mark.parametrize(
    ("directory", "document"),
    [
        (NAME, "slots: ["),
        ("alias", f"name: {NAME}\nlayer: source\nslots: {{code_maps: []}}"),
        ("alias", f"name: {NAME}\n"),
    ],
    ids=["invalid-yaml", "invalid-slot-schema", "missing-layer"],
)
def test_malformed_manifest_in_later_root_blocks_the_earlier_pack(
    tmp_path, caplog, directory, document
):
    earlier, later, last = (tmp_path / name for name in ("earlier", "later", "last"))
    original = _pack(earlier)
    _pack(earlier, "unrelated")
    bad = _pack(later, directory=directory)
    (bad / "manifest.yaml").write_text(document, encoding="utf-8")

    server = _server(KnowledgeCatalogue([earlier, later]))
    assert server.call("knowledge_pack", NAME)["code"] == "NOT_FOUND"
    listed = server.call("knowledge_catalogue")
    assert [pack["name"] for pack in listed["packs"]] == ["unrelated"]
    assert str(original / "manifest.yaml") in caplog.text
    assert str(bad / "manifest.yaml") in caplog.text

    _pack(last, version="3")
    assert (
        KnowledgeCatalogue([earlier, later, last]).get_pack(NAME).manifest.version
        == "3"
    )


@pytest.mark.parametrize(
    ("slot", "file", "text"),
    [
        ("null_codes", "null-codes.yaml", "answer: ["),
        ("null_codes", "null-codes.yaml", "answer: []\nanswer: []\n"),
        (
            "null_codes",
            "null-codes.yaml",
            yaml.safe_dump({"answers": [NULL_CODE, NULL_CODE]}),
        ),
        (
            "null_codes",
            "null-codes.yaml",
            yaml.safe_dump({"answers": [{**NULL_CODE, "code": 0}]}),
        ),
        (
            "null_codes",
            "null-codes.yaml",
            yaml.safe_dump(
                {"answers": [{**NULL_CODE, "reason": {**REASON, "system": "relative"}}]}
            ),
        ),
        ("code_maps", "score.json", "{"),
        ("code_maps", "score.json", '{"01": 1, "01": 2}'),
        ("code_maps", "score.json", '{"01": "1"}'),
        ("code_maps", "score.json", '{"01": true}'),
        ("code_maps", "score.json", '{"01": 1e999}'),
        ("shape_presets", "first.yaml", "shapes: ["),
        ("shape_presets", "first.yaml", "shapes: {name: sample}"),
        ("shape_presets", "first.yaml", "shapes: [sample]"),
    ],
)
def test_invalid_assets_fail_the_selected_pack_read(
    synthetic_pack, slot, file, text, caplog
):
    (synthetic_pack / file).write_text(text, encoding="utf-8")
    fallback = synthetic_pack.parent.parent.parent / "fallback"
    _pack(fallback, version="1")
    _pack(fallback, "unrelated")
    catalogue = KnowledgeCatalogue([fallback, synthetic_pack.parent.parent])
    with pytest.raises(PackSlotError, match=slot):
        catalogue.get_pack(NAME)
    response = _server(catalogue).call("knowledge_pack", NAME)
    assert response["code"] == "BACKEND_UNAVAIL"
    assert slot in response["message"]
    assert str(synthetic_pack) not in response["message"]
    assert str(synthetic_pack / file) in caplog.text
    assert catalogue.get_pack("unrelated") is not None


@pytest.mark.parametrize("kind", ["missing", "absolute", "traversal", "symlink"])
def test_slot_paths_are_pack_local(tmp_path, kind):
    outside = tmp_path / "outside.yaml"
    outside.write_text("shapes: []", encoding="utf-8")
    files = {
        "missing": "missing.yaml",
        "absolute": str(outside),
        "traversal": "../../../outside.yaml",
        "symlink": "link.yaml",
    }
    root = tmp_path / "packs"
    pack = _pack(root, slots={"shape_presets": [files[kind]]})
    if kind == "symlink":
        (pack / "link.yaml").symlink_to(outside)
    with pytest.raises(PackSlotError, match="shape_presets"):
        KnowledgeCatalogue(root).get_pack(NAME)


def test_host_shares_effective_pack_reads_with_plugins(synthetic_pack, monkeypatch):
    class PackConsumer:
        name = "test_pack_consumer"
        config_cls = None

        def build(self, context, config):
            assert context.knowledge_packs is not None
            return context.knowledge_packs.get_pack(NAME, layer="source")

        def register(self, server, state):
            pass

    monkeypatch.setattr("groundworkers.app.discover_plugins", lambda: ([PackConsumer()], {}))
    root = synthetic_pack.parent.parent
    config = build_app_config_from_stack(
        build_cdm_stack(groundworkers={"knowledge_packs_roots": [str(root)]})
    )
    app = build_application(config)
    selected = app.plugins["test_pack_consumer"]
    selected.manifest.slot_files.code_maps.clear()
    served = create_server(config, app).call("knowledge_pack", NAME, layer="source")
    assert (
        served["slots"]["code_maps"]["sample-score"]["sha256"]
        == selected.slots.code_maps["sample-score"].sha256
    )
    assert served["origin"]["relative_path"] == selected.manifest.origin.relative_path
