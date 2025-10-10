# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Util functions to retrieve text units from a collection."""

from typing import Any, cast

import pandas as pd

from graphrag.data_model.entity import Entity
from graphrag.data_model.text_unit import TextUnit


def get_candidate_text_units(
    selected_entities: list[Entity],
    text_units: list[TextUnit],
) -> pd.DataFrame:
    """Get all text units that are associated to selected entities."""
    # Inline flatten the ids for efficiency
    selected_text_ids_set = set(
        item
        for entity in selected_entities
        if entity.text_unit_ids
        for item in entity.text_unit_ids
    )
    # Use set lookup for O(1) filtering
    selected_text_units = [
        unit for unit in text_units if unit.id in selected_text_ids_set
    ]
    return to_text_unit_dataframe(selected_text_units)


def to_text_unit_dataframe(text_units: list[TextUnit]) -> pd.DataFrame:
    """Convert a list of text units to a pandas dataframe."""
    if len(text_units) == 0:
        return pd.DataFrame()

    header = ["id", "text"]
    # Only use attributes from the first element if they exist; skip costly filtering on every row
    attributes = text_units[0].attributes
    attribute_cols = (
        [col for col in attributes.keys() if col not in header] if attributes else []
    )
    header.extend(attribute_cols)

    # Preallocate records list if possible for memory & append speed (Python lists overallocate automatically, so this isn't strictly needed but is minimal cost)
    records = []
    # Use local variable to avoid repeated attribute lookups
    attr_col_list = attribute_cols
    append_record = records.append
    for unit in text_units:
        attrs = unit.attributes or {}
        new_record = [unit.short_id, unit.text]
        for field in attr_col_list:
            # Avoids repeated dict get and string conversion for empty values
            val = attrs.get(field)
            new_record.append(str(val) if val is not None and val != "" else "")
        append_record(new_record)

    return pd.DataFrame(records, columns=cast("Any", header))
