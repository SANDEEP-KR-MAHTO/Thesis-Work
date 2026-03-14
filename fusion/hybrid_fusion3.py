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


def hybrid_diffusion_randomwalk(graph_list, steps=2):

    V = len(graph_list)
    N = graph_list[0].shape[0]

    S_total = sparse.csr_matrix((N, N))

    for W in graph_list:

        W_diff = diffusion_step(W, steps)

        W_rw = random_walk_step(W, steps)

        W_hybrid = (W_diff + W_rw) * 0.5

        S_total += W_hybrid

    S = S_total * (1.0 / V)

    return S
