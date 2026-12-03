import tomllib
from pathlib import Path


def test_no_uv_sources_in_published_metadata() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    metadata = tomllib.loads(pyproject.read_text(encoding="utf-8"))

    # RELEASE BLOCKER. No source pins may survive into a publishable artifact.
    assert "sources" not in metadata.get("tool", {}).get("uv", {})
