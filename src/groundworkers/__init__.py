"""Groundworkers: read-only agentic access to OMOP vocabularies and concepts.

Configuration-locator resolution belongs to the console/server entry point.
Importing the package as a library must not read or mutate process environment
state.
"""

__all__ = ["__version__"]

__version__: str


def __getattr__(name: str) -> str:
    if name != "__version__":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("groundworkers")
    except PackageNotFoundError:
        return "0+unknown"
