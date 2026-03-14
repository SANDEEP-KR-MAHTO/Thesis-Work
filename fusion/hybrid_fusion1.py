import numpy as np
from scipy import sparse


def diffusion_step(W, steps=2):

    degrees = W.sum(axis=1).A1
    degrees[degrees == 0] = 1

    D_inv = sparse.diags(1.0 / degrees)

    P = D_inv @ W

    P_power = P.copy()
    W_diff = P_power.copy()

    for _ in range(2, steps + 1):
        P_power = P_power @ P
        W_diff = W_diff + P_power

    return W_diff


def hybrid_diffusion_weighted(graph_list, steps=2):

    V = len(graph_list)
    N = graph_list[0].shape[0]

    diff_graphs = []
    weights = []

    # Step 1: Diffusion on each view
    for W in graph_list:

        W_diff = diffusion_step(W, steps)

        diff_graphs.append(W_diff)

        weight = np.sqrt(W_diff.multiply(W_diff).sum())

        weights.append(weight)

    weights = np.array(weights)

    weights = weights / weights.sum()

    # Step 2: Weighted fusion
    S = sparse.csr_matrix((N, N))

    for v in range(V):

        S += weights[v] * diff_graphs[v]

    return S
