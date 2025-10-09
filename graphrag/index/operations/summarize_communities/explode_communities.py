# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Explode a list of communities into nodes for filtering."""

import pandas as pd

from graphrag.data_model.schemas import (
    COMMUNITY_ID,
)


def explode_communities(
    communities: pd.DataFrame, entities: pd.DataFrame
) -> pd.DataFrame:
    """Explode a list of communities into nodes for filtering."""
    # Move filtering columns selection before explode to reduce unnecessary data in memory
    community_join = communities[["community", "level", "entity_ids"]].explode(
        "entity_ids", ignore_index=True
    )
    # Use merge with suffixes to avoid creating unnecessary duplicate columns
    nodes = pd.merge(
        entities,
        community_join,
        left_on="id",
        right_on="entity_ids",
        how="left",
        copy=False,
    )
    # Use Boolean indexing on DataFrame to avoid using .loc twice
    res = nodes[nodes[COMMUNITY_ID] != -1]
    return res
