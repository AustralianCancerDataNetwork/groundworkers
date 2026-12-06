from __future__ import annotations

import os

import pytest

from tests.support.contract_probes import main
from tests.support.pack_concepts import is_seeded_fixture


@pytest.mark.required_integration
@pytest.mark.parametrize("guard", [[], ["--no-network"]], ids=["open", "no-network"])
def test_fixture_contract_probes(tmp_path, guard):
    if os.getenv("GROUNDWORKERS_REQUIRE_INTEGRATION") != "1":
        pytest.skip(
            "fixture contract probes run against the seeded PostgreSQL vocabulary"
        )
    exit_code = main(["--suite", "fixture", *guard, "--output-dir", str(tmp_path)])
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert exit_code == 0, summary
    if guard:
        assert "Blocked attempts: 0" in summary


@pytest.mark.optional_integration
def test_full_contract_probes(graph_adapter, tmp_path):
    if is_seeded_fixture(graph_adapter):
        pytest.skip("full contract probes require a released vocabulary")
    exit_code = main(["--suite", "full", "--output-dir", str(tmp_path)])
    assert exit_code == 0, (tmp_path / "summary.md").read_text(encoding="utf-8")
