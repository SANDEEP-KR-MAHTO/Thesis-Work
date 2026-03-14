import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds


def optimize_graph_fusion(graph_list, max_iter=200, rank_ratio=0.1, tol=1e-4):

    V = len(graph_list)
    N = graph_list[0].shape[0]

    # ---- Initialization ----
    S = sparse.csr_matrix((N, N))

    for W in graph_list:
        S += W

    S = S / V

    weights = np.ones(V) / V

    for iteration in range(max_iter):

        S_prev = S.copy()

        # --------------------------
        # Update weights
        # --------------------------
        new_weights = []

        for v in range(V):

            diff = S - graph_list[v]

            val = np.sqrt(diff.multiply(diff).sum())

            new_weights.append(1.0 / (val + 1e-8))

        new_weights = np.array(new_weights)
        new_weights = new_weights / new_weights.sum()

        weights = new_weights

        # --------------------------
        # Update fused graph
        # --------------------------
        S = sparse.csr_matrix((N, N))

        for v in range(V):
            S += weights[v] * graph_list[v]

        # --------------------------
        # Low-rank projection
        # --------------------------
        k = max(2, int(rank_ratio * N))

        U, S_vals, Vt = svds(S, k=k)

        S_low = U @ np.diag(S_vals) @ Vt

        S = sparse.csr_matrix(S_low)

        # --------------------------
        # Convergence check
        # --------------------------
        diff_norm = np.linalg.norm((S - S_prev).toarray())

        if diff_norm < tol:
            break

    return S, weights
