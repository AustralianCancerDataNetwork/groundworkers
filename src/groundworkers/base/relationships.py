"""Canonical OMOP mapping relationship identifiers."""

MAPS_TO_IDS = frozenset({"Maps to"})
MAPS_TO_VALUE_IDS = frozenset({"Maps to value"})
MAPS_TO_UNIT_IDS = frozenset({"Maps to unit"})
MAPPING_RELATIONSHIP_IDS = MAPS_TO_IDS | MAPS_TO_VALUE_IDS | MAPS_TO_UNIT_IDS
