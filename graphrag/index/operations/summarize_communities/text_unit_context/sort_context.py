# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Sort local context by total degree of associated nodes in descending order."""

import logging

import pandas as pd

import graphrag.data_model.schemas as schemas
from graphrag.tokenizer.tokenizer import Tokenizer

logger = logging.getLogger(__name__)


def get_context_string(
    text_units: list[dict],
    sub_community_reports: list[dict] | None = None,
) -> str:
    """Concatenate structured data into a context string."""
    contexts = []
    # Faster filtering using list comprehension
    if sub_community_reports:
        # Avoid repeated use of str.strip and dictionary lookup
        id_key = schemas.COMMUNITY_ID
        filtered_reports = [
            report
            for report in sub_community_reports
            if (
                id_key in report
                and report[id_key]
                and isinstance(report[id_key], str)
                and report[id_key].strip() != ""
            )
            or (
                id_key in report
                and report[id_key]
                and not isinstance(report[id_key], str)
            )
        ]
        if filtered_reports:
            report_df = pd.DataFrame(filtered_reports).drop_duplicates()
            if not report_df.empty:
                # Avoid dtype comparison to float if column doesn't exist
                dtype_val = (
                    report_df[id_key].dtype if id_key in report_df.columns else None
                )
                if dtype_val == float:
                    report_df[id_key] = report_df[id_key].astype(int)
                report_string = (
                    f"----REPORTS-----\n{report_df.to_csv(index=False, sep=',')}"
                )
                contexts.append(report_string)

    # Faster filtering for text_units
    filtered_units = [
        unit
        for unit in text_units
        if (
            "id" in unit
            and unit["id"]
            and isinstance(unit["id"], str)
            and unit["id"].strip() != ""
        )
        or ("id" in unit and unit["id"] and not isinstance(unit["id"], str))
    ]
    if filtered_units:
        text_units_df = pd.DataFrame(filtered_units).drop_duplicates()
        if not text_units_df.empty:
            # Avoid dtype comparison to float if column doesn't exist
            dtype_val = (
                text_units_df["id"].dtype if "id" in text_units_df.columns else None
            )
            if dtype_val == float:
                text_units_df["id"] = text_units_df["id"].astype(int)
            text_unit_string = (
                f"-----SOURCES-----\n{text_units_df.to_csv(index=False, sep=',')}"
            )
            contexts.append(text_unit_string)

    return "\n\n".join(contexts)


def sort_context(
    local_context: list[dict],
    tokenizer: Tokenizer,
    sub_community_reports: list[dict] | None = None,
    max_context_tokens: int | None = None,
) -> str:
    """Sort local context (list of text units) by total degree of associated nodes in descending order."""
    sorted_text_units = sorted(
        local_context, key=lambda x: x[schemas.ENTITY_DEGREE], reverse=True
    )

    current_text_units = []
    context_string = ""
    for record in sorted_text_units:
        current_text_units.append(record)
        if max_context_tokens:
            new_context_string = get_context_string(
                current_text_units, sub_community_reports
            )
            if tokenizer.num_tokens(new_context_string) > max_context_tokens:
                break

            context_string = new_context_string

    if context_string == "":
        return get_context_string(sorted_text_units, sub_community_reports)

    return context_string
