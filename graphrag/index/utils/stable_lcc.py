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

    # Avoid unnecessary copy: largest_connected_component already returns a subgraph (a view, not a copy)
    # so explicitly copy the result to ensure mutability if needed for downstream funcs
    largest_cc = cast("nx.Graph", largest_connected_component(graph))
    # Avoid extra copying by combining normalize_node_names with the stabilized graph creation
    normalized_graph = normalize_node_names(largest_cc)
    return _stabilize_graph(normalized_graph)


def _stabilize_graph(graph: nx.Graph) -> nx.Graph:
    """Ensure an undirected graph with the same relationships will always be read the same way."""
    fixed_graph = nx.DiGraph() if graph.is_directed() else nx.Graph()

    # Use sorted iterator directly, avoid list allocation where possible
    sorted_nodes = sorted(graph.nodes(data=True), key=lambda x: x[0])
    fixed_graph.add_nodes_from(sorted_nodes)

    edges = graph.edges(data=True)
    if not graph.is_directed():
        # For undirected graphs, sort node pairs ONCE per edge while iterating (faster than list+map)
        edge_gen = ((min(u, v), max(u, v), d) for u, v, d in edges)
    else:
        edge_gen = edges

    # Avoid repeated string formatting and lambda call in sort key by sorting tuple directly
    # (source, target) tuple will be sorted lexicographically and is stable for our use-case
    # For directed graphs the order matters, for undirected we already min/max above
    edge_list = sorted(edge_gen, key=lambda x: (x[0], x[1]))

    fixed_graph.add_edges_from(edge_list)
    return fixed_graph


def normalize_node_names(graph: nx.Graph | nx.DiGraph) -> nx.Graph | nx.DiGraph:
    """Normalize node names."""
    # Use map directly for performance, avoid unnecessary inline comment disables
    node_mapping = {node: html.unescape(node.upper().strip()) for node in graph.nodes()}
    return nx.relabel_nodes(graph, node_mapping)
