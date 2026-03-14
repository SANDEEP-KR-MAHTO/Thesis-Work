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


def hybrid_diffusion_rw_lowrank(graph_list, steps=2, rank_ratio=0.1):

    V = len(graph_list)
    N = graph_list[0].shape[0]

    S_total = sparse.csr_matrix((N, N))

    # Propagation
    for W in graph_list:

        W_diff = diffusion_step(W, steps)

        W_rw = random_walk_step(W, steps)

        W_prop = (W_diff + W_rw) * 0.5

        S_total += W_prop

    S_avg = S_total * (1.0 / V)

    # Low-rank approximation
    k = max(2, int(rank_ratio * N))

    U, S, Vt = svds(S_avg, k=k)

    S_low = U @ np.diag(S) @ Vt

    return sparse.csr_matrix(S_low)
