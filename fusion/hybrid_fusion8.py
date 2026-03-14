import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds


def diffusion_step(W, steps=2):

    degrees = W.sum(axis=1).A1
    degrees[degrees == 0] = 1

    D_inv = sparse.diags(1.0 / degrees)

    P = D_inv @ W

    P_power = P.copy()
    W_diff = P_power.copy()

    for _ in range(2, steps + 1):
        P_power = P_power @ P
        W_diff += P_power

    return W_diff


def random_walk_step(W, steps=2):

    degrees = W.sum(axis=1).A1
    degrees[degrees == 0] = 1

    D_inv = sparse.diags(1.0 / degrees)

    P = D_inv @ W

    walk = P.copy()
    total = walk.copy()

    for _ in range(2, steps + 1):
        walk = walk @ P
        total += walk

    return total


def hybrid_diffusion_rw_weighted_lowrank(graph_list, steps=2, rank_ratio=0.1):

    V = len(graph_list)
    N = graph_list[0].shape[0]

    prop_graphs = []
    weights = []

    # Step 1 — Propagation
    for W in graph_list:

        W_diff = diffusion_step(W, steps)

        W_rw = random_walk_step(W, steps)

        W_prop = (W_diff + W_rw) * 0.5

        prop_graphs.append(W_prop)

        weight = np.sqrt(W_prop.multiply(W_prop).sum())

        weights.append(weight)

    weights = np.array(weights)
    weights = weights / weights.sum()

    # Step 2 — Weighted fusion
    S = sparse.csr_matrix((N, N))

    for v in range(V):
        S += weights[v] * prop_graphs[v]

    # Step 3 — Low rank approximation
    k = max(2, int(rank_ratio * N))

    U, S_vals, Vt = svds(S, k=k)

    S_low = U @ np.diag(S_vals) @ Vt

    return sparse.csr_matrix(S_low)
