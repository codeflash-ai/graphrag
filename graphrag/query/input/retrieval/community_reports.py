# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Util functions to retrieve community reports from a collection."""

from typing import Any, cast

import pandas as pd

from graphrag.data_model.community_report import CommunityReport
from graphrag.data_model.entity import Entity


def get_candidate_communities(
    selected_entities: list[Entity],
    community_reports: list[CommunityReport],
    include_community_rank: bool = False,
    use_community_summary: bool = False,
) -> pd.DataFrame:
    """Get all communities that are related to selected entities."""
    # Flatten all community_ids from selected_entities in a single pass
    selected_community_ids = [
        community_id
        for entity in selected_entities
        if entity.community_ids
        for community_id in entity.community_ids
    ]
    if not selected_community_ids:
        # Early exit for empty case to avoid unnecessary looping
        return pd.DataFrame()
    selected_community_ids_set = set(selected_community_ids)

    # Use set lookup for faster membership checks
    selected_reports = [
        community
        for community in community_reports
        if community.id in selected_community_ids_set
    ]
    return to_community_report_dataframe(
        reports=selected_reports,
        include_community_rank=include_community_rank,
        use_community_summary=use_community_summary,
    )


def to_community_report_dataframe(
    reports: list[CommunityReport],
    include_community_rank: bool = False,
    use_community_summary: bool = False,
) -> pd.DataFrame:
    """Convert a list of communities to a pandas dataframe."""
    if len(reports) == 0:
        return pd.DataFrame()

    # add header
    header = ["id", "title"]
    first_attributes = reports[0].attributes if reports[0].attributes else {}
    attribute_cols = [col for col in first_attributes.keys() if col not in header]
    header.extend(attribute_cols)
    header.append("summary" if use_community_summary else "content")
    if include_community_rank:
        header.append("rank")

    # Precalculate to avoid repeated dot lookups and minimize allocations in loop
    use_rank = include_community_rank
    summary_field = "summary" if use_community_summary else "full_content"

    # Optimize the attribute_cols access path and .get
    attr_count = len(attribute_cols)
    rec_append = records_append = []
    make_record = []
    records = []
    for report in reports:
        attrs = report.attributes if report.attributes else {}
        # Use tuple unpacking and pre-allocated list for performance
        new_record = [
            report.short_id if report.short_id else "",
            report.title,
        ]
        # Only lookup in attrs once per field, and avoid attributes.get(field) if key is missing
        # Also, str(attrs[v]) if exists, else ""
        for field in attribute_cols:
            val = attrs.get(field, "")
            new_record.append(str(val) if val != "" else "")
        # Get summary/full_content
        new_record.append(getattr(report, summary_field))
        if use_rank:
            new_record.append(str(report.rank))
        records.append(new_record)
    return pd.DataFrame(records, columns=cast("Any", header))
