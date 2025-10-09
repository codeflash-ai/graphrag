# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A module containing run_workflow method definition."""

import logging

import pandas as pd

from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.data_model.schemas import TEXT_UNITS_FINAL_COLUMNS
from graphrag.index.typing.context import PipelineRunContext
from graphrag.index.typing.workflow import WorkflowFunctionOutput
from graphrag.utils.storage import (
    load_table_from_storage,
    storage_has_table,
    write_table_to_storage,
)

logger = logging.getLogger(__name__)


async def run_workflow(
    config: GraphRagConfig,
    context: PipelineRunContext,
) -> WorkflowFunctionOutput:
    """All the steps to transform the text units."""
    logger.info("Workflow started: create_final_text_units")
    text_units = await load_table_from_storage("text_units", context.output_storage)
    final_entities = await load_table_from_storage("entities", context.output_storage)
    final_relationships = await load_table_from_storage(
        "relationships", context.output_storage
    )
    final_covariates = None
    if config.extract_claims.enabled and await storage_has_table(
        "covariates", context.output_storage
    ):
        final_covariates = await load_table_from_storage(
            "covariates", context.output_storage
        )

    output = create_final_text_units(
        text_units,
        final_entities,
        final_relationships,
        final_covariates,
    )

    await write_table_to_storage(output, "text_units", context.output_storage)

    logger.info("Workflow completed: create_final_text_units")
    return WorkflowFunctionOutput(result=output)


def create_final_text_units(
    text_units: pd.DataFrame,
    final_entities: pd.DataFrame,
    final_relationships: pd.DataFrame,
    final_covariates: pd.DataFrame | None,
) -> pd.DataFrame:
    """All the steps to transform the text units."""
    selected = text_units.loc[:, ["id", "text", "document_ids", "n_tokens"]]
    selected["human_readable_id"] = selected.index

    # Precompute joins outside
    entity_join = _entities(final_entities)
    relationship_join = _relationships(final_relationships)

    # Use merges with "id" as index for better efficiency on large dataframes
    # Setting index first can improve merge performance, especially for repeated merges:
    selected = selected.set_index("id")
    entity_join = entity_join.set_index("id")
    relationship_join = relationship_join.set_index("id")

    entity_joined = selected.join(entity_join, how="left", rsuffix="_entity")
    relationship_joined = entity_joined.join(relationship_join, how="left", rsuffix="_rel")
    final_joined = relationship_joined

    if final_covariates is not None:
        covariate_join = _covariates(final_covariates).set_index("id")
        final_joined = relationship_joined.join(covariate_join, how="left", rsuffix="_cov")
    else:
        final_joined["covariate_ids"] = [[]] * len(final_joined)

    # Avoid expensive reset_index for multiple steps, only once at the end
    aggregated = final_joined.groupby("id", sort=False, group_keys=False).agg("first")
    aggregated = aggregated.reset_index()

    return aggregated.loc[
        :,
        TEXT_UNITS_FINAL_COLUMNS,
    ]


def _entities(df: pd.DataFrame) -> pd.DataFrame:
    # Avoid extra object copies and chaining; use direct explode and groupby
    unrolled = df.loc[:, ["id", "text_unit_ids"]].explode("text_unit_ids")
    # groupby with group_keys=False prevents storing keys in internals; slightly better memory
    entity_ids_df = unrolled.groupby("text_unit_ids", sort=False, group_keys=False)["id"].unique().reset_index()
    entity_ids_df = entity_ids_df.rename(columns={"text_unit_ids": "id", "id": "entity_ids"})
    return entity_ids_df


def _relationships(df: pd.DataFrame) -> pd.DataFrame:
    unrolled = df.loc[:, ["id", "text_unit_ids"]].explode("text_unit_ids")
    relationship_ids_df = unrolled.groupby("text_unit_ids", sort=False, group_keys=False)["id"].unique().reset_index()
    relationship_ids_df = relationship_ids_df.rename(columns={"text_unit_ids": "id", "id": "relationship_ids"})
    return relationship_ids_df


def _covariates(df: pd.DataFrame) -> pd.DataFrame:
    # Only one explode needed; df is already one-to-one for covariates
    covariate_ids_df = df.loc[:, ["id", "text_unit_id"]].groupby("text_unit_id", sort=False, group_keys=False)["id"].unique().reset_index()
    covariate_ids_df = covariate_ids_df.rename(columns={"text_unit_id": "id", "id": "covariate_ids"})
    return covariate_ids_df


def _join(left, right):
    # Deprecated in main function in favor of .set_index/.join for better performance there
    # But keep merge for signature compatibility
    return left.merge(
        right,
        on="id",
        how="left",
        suffixes=["_1", "_2"],
    )
