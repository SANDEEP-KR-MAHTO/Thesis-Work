import numpy as np
from scipy import sparse


def fuse_average(graph_list, keep_sparse=True):
    """
    Simple average fusion:
        S = (1/V) * sum_v W^(v)

    Parameters
    ----------
    graph_list : list of sparse matrices
        Each element is N x N adjacency matrix

    keep_sparse : bool
        If True, keep output sparse

    Returns
    -------
    S : fused graph
    """

    V = len(graph_list)
    if V == 0:
        raise ValueError("Empty graph list.")

    # initialize with first graph
    S = graph_list[0].copy()

    for v in range(1, V):
        S = S + graph_list[v]

    S = S * (1.0 / V)

    if not keep_sparse:
        S = S.toarray()

    return S





def fuse_edge_frequency(graph_list, keep_sparse=True):
    """
    Edge Frequency Fusion.

    Edges appearing in more views receive larger weight.

    Parameters
    ----------
    graph_list : list of sparse adjacency matrices
    keep_sparse : bool

    Returns
    -------
    S : fused graph
    """

    V = len(graph_list)
    N = graph_list[0].shape[0]

    # Sum of adjacency matrices
    S_sum = sparse.csr_matrix((N, N))

    # Edge frequency counter
    F = sparse.csr_matrix((N, N))

    for W in graph_list:
        S_sum = S_sum + W

        # count edges
        F = F + (W > 0).astype(float)

    # average weights
    S_avg = S_sum * (1.0 / V)

    # normalize frequency
    F = F * (1.0 / V)

    # element-wise multiply
    S = S_avg.multiply(F)

    if not keep_sparse:
        S = S.toarray()

    return S





def fuse_diffusion(graph_list, steps=2):
    """
    Graph diffusion fusion

    steps = number of diffusion steps
    """

    V = len(graph_list)
    N = graph_list[0].shape[0]

    S_total = sparse.csr_matrix((N, N))

    for W in graph_list:

        # degree matrix
        degrees = W.sum(axis=1).A1
        degrees[degrees == 0] = 1

        D_inv = sparse.diags(1.0 / degrees)

        # transition matrix
        P = D_inv @ W

        # diffusion
        P_power = P.copy()
        W_diff = P_power.copy()

        for _ in range(2, steps + 1):
            P_power = P_power @ P
            W_diff = W_diff + P_power

        S_total = S_total + W_diff

    S_fused = S_total * (1.0 / V)

    return S_fused



def fuse_weighted(graph_list):
    """
    Weighted graph fusion based on Frobenius norm
    """

    V = len(graph_list)
    N = graph_list[0].shape[0]

    weights = []

    # compute graph importance
    for W in graph_list:
        weight = np.sqrt(W.multiply(W).sum())
        weights.append(weight)

    weights = np.array(weights)
    weights = weights / weights.sum()

    S = sparse.csr_matrix((N, N))

    for v in range(V):
        S = S + weights[v] * graph_list[v]

    return S


def fuse_laplacian(graph_list):

    from scipy import sparse

    V = len(graph_list)
    N = graph_list[0].shape[0]

    L_total = sparse.csr_matrix((N, N))

    for W in graph_list:

        degrees = W.sum(axis=1).A1
        D = sparse.diags(degrees)

        L = D - W

        L_total += L

    L_avg = L_total * (1.0 / V)

    degrees = L_avg.diagonal()
    W_fused = sparse.diags(degrees) - L_avg

    return W_fused

def fuse_random_walk(graph_list, steps=2):

    from scipy import sparse

    V = len(graph_list)
    N = graph_list[0].shape[0]

    S_total = sparse.csr_matrix((N, N))

    for W in graph_list:

        degrees = W.sum(axis=1).A1
        degrees[degrees == 0] = 1

        D_inv = sparse.diags(1.0 / degrees)

        P = D_inv @ W

        walk = P.copy()
        total = walk.copy()

        for _ in range(2, steps + 1):

            walk = walk @ P
            total += walk

        S_total += total

    return S_total * (1.0 / V)

def fuse_low_rank(graph_list, rank_ratio=0.1):

    import numpy as np
    from scipy import sparse
    from scipy.sparse.linalg import svds

    V = len(graph_list)
    N = graph_list[0].shape[0]

    S_avg = sparse.csr_matrix((N, N))

    for W in graph_list:
        S_avg += W

    S_avg = S_avg * (1.0 / V)

    k = max(2, int(rank_ratio * N))

    u, s, vt = svds(S_avg, k=k)

    S_low = (u @ np.diag(s) @ vt)

    return sparse.csr_matrix(S_low)




