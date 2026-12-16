"""Expose your NetworkX graph to HopCheck for citation_truth.

Replace build_graph() with however you load/build your real graph, e.g.:
    return nx.read_graphml("policy_graph.graphml")
Predicate convention: edge attribute 'predicate' (configurable in hopcheck.yaml).
"""
import networkx as nx

def build_graph() -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_edge("acme_holdings", "acme_services", predicate="owns")
    g.add_edge("acme_services", "dept_x", predicate="contracted_by")
    g.add_edge("dept_x", "finance_team", predicate="approvals_by")
    return g

GRAPH = build_graph()