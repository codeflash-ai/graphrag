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
    selected_text_ids = [
        entity.text_unit_ids for entity in selected_entities if entity.text_unit_ids
    ]
    selected_text_ids = [item for sublist in selected_text_ids for item in sublist]
    selected_text_units = [unit for unit in text_units if unit.id in selected_text_ids]
    return to_text_unit_dataframe(selected_text_units)


def to_text_unit_dataframe(text_units: list[TextUnit]) -> pd.DataFrame:
    """Convert a list of text units to a pandas dataframe."""
    if len(text_units) == 0:
        return pd.DataFrame()

    header = ["id", "text"]
    attr = text_units[0].attributes
    attribute_cols = list(attr.keys()) if attr else []
    attribute_cols = [col for col in attribute_cols if col not in header]
    header.extend(attribute_cols)

    # Pre-compute attribute_cols length for tightest loop
    attr_len = len(attribute_cols)
    records = []
    append = records.append

    for unit in text_units:
        unit_attrs = unit.attributes if unit.attributes else {}
        # Use local vars for fast attribute access
        rec = [unit.short_id, unit.text]
        get = unit_attrs.get
        # Use list comprehension and avoid unnecessary str() and .get
        for field in attribute_cols:
            v = get(field, "")
            # Only call str if needed; cheaper to handle "" cases as string is already ""
            if v:
                rec.append(str(v))
            else:
                rec.append("")
        append(rec)

    return pd.DataFrame(records, columns=cast("Any", header))
