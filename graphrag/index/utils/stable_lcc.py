# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A module for producing a stable largest connected component, i.e. same input graph == same output lcc."""

import html
from typing import cast

import networkx as nx


def stable_largest_connected_component(graph: nx.Graph) -> nx.Graph:
    """Return the largest connected component of the graph, with nodes and edges sorted in a stable way."""
    # NOTE: The import is done here to reduce the initial import time of the module
    from graspologic.utils import largest_connected_component

    graph = graph.copy()
    graph = cast("nx.Graph", largest_connected_component(graph))
    graph = normalize_node_names(graph)
    return _stabilize_graph(graph)


def _stabilize_graph(graph: nx.Graph) -> nx.Graph:
    """Ensure an undirected graph with the same relationships will always be read the same way."""
    fixed_graph = nx.DiGraph() if graph.is_directed() else nx.Graph()

    # Sort nodes by their key for stability; directly materialize the sorted list
    sorted_nodes = sorted(graph.nodes(data=True), key=lambda x: x[0])
    fixed_graph.add_nodes_from(sorted_nodes)

    is_directed = graph.is_directed()

    # Pre-define the edge normalization depending on directed/undirected to avoid branching inside loop
    if not is_directed:
        # For undirected graph, ensure sorted node ordering in edges
        def stable_edge_items(edges_iter):
            for source, target, edge_data in edges_iter:
                # Swap so smaller node key is always first (to ensure stable ordering)
                if source > target:
                    source, target = target, source
                yield (source, target, edge_data)

        norm_edges = stable_edge_items(graph.edges(data=True))
    else:
        norm_edges = graph.edges(data=True)

    # Use tuple comparison for stable, deterministic edge ordering
    edges = sorted(norm_edges, key=lambda e: (e[0], e[1]))
    fixed_graph.add_edges_from(edges)
    return fixed_graph


def normalize_node_names(graph: nx.Graph | nx.DiGraph) -> nx.Graph | nx.DiGraph:
    """Normalize node names."""
    node_mapping = {node: html.unescape(node.upper().strip()) for node in graph.nodes()}  # type: ignore
    return nx.relabel_nodes(graph, node_mapping)
