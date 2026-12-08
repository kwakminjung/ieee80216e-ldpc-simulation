"""Tanner graph of H: one edge per 1 of H, plus index tables for fast message passing."""

from collections import namedtuple

import numpy as np

TannerGraph = namedtuple("TannerGraph", "edge_check edge_var check_edges var_edges check_vars num_edges")


def build_tanner_graph(H):
    """Edges of the Tanner graph, numbered 0 .. E-1 in row order of H.

    Edge e joins check node edge_check[e] and variable (bit) node edge_var[e];
    there is one edge for every 1 of H (E = 1824 for our H).

    The decoder keeps one message per edge in an array of length E. To combine
    the messages of one node it uses padded tables (rows shorter than the
    maximum degree are filled with the dummy index E, which points at a neutral
    extra entry appended by the decoder):

        check_edges[c] : edges of check c       (m x max check degree)  -> V(c)
        var_edges[v]   : edges of variable v    (n x max variable degree) -> C(v)
        check_vars[c]  : variables of check c   (m x max check degree, dummy = n)

    Parameters
    ----------
    H : (m, n) 0/1 array

    Returns
    -------
    TannerGraph namedtuple of the arrays above and num_edges = E
    """
    H = np.asarray(H)
    m, n = H.shape
    edge_check, edge_var = np.nonzero(H)                  # row-major: edges of check 0 first
    num_edges = edge_check.size

    def padded(groups, fill):
        width = max(len(g) for g in groups)
        table = np.full((len(groups), width), fill, dtype=np.int64)
        for i, g in enumerate(groups):
            table[i, :len(g)] = g
        return table

    edges = np.arange(num_edges)
    check_edges = padded([edges[edge_check == c] for c in range(m)], num_edges)
    var_edges = padded([edges[edge_var == v] for v in range(n)], num_edges)
    check_vars = padded([edge_var[edge_check == c] for c in range(m)], n)
    return TannerGraph(edge_check, edge_var, check_edges, var_edges, check_vars, num_edges)
