# loaders/graph_loader.py

import os
import math
import numpy as np
import scipy.io as scio
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from graphs.get_sim_graph import get_sim_graph


def normalize_graph(A, normalize_type="sym"):
    """
    Normalize adjacency matrix.

    normalize_type:
        "none" → raw adjacency
        "row"  → row-normalized
        "sym"  → symmetric normalized (D^{-1/2} A D^{-1/2})
    """

    if normalize_type == "none":
        return A

    if normalize_type == "row":
        degrees = np.array(A.sum(axis=1)).flatten()
        degrees[degrees == 0] = 1
        D_inv = sparse.diags(1.0 / degrees)
        return D_inv @ A

    if normalize_type == "sym":
        degrees = np.array(A.sum(axis=1)).flatten()
        degrees[degrees == 0] = 1
        D_inv_sqrt = sparse.diags(1.0 / np.sqrt(degrees))
        return D_inv_sqrt @ A @ D_inv_sqrt

    raise ValueError("Unknown normalization type.")
    

def load_multiview_graph_dataset(
    mat_path,
    graph_k=None,
    normalize_type="sym",
    keep_sparse=True,
    check_connectivity=True,
):
    """
    Loads a multi-view dataset and constructs view-specific graphs.

    Returns:
        graph_list  : list of adjacency matrices (one per view)
        Xlist       : list of feature matrices
        labels      : ground truth labels
        num_clusters
        num_views
        num_samples
    """

    data = scio.loadmat(mat_path)

    # ---------------------------
    # Load labels
    # ---------------------------
    if "y" in data:
        labels = data["y"]
    elif "Y" in data:
        labels = data["Y"]
    else:
        raise ValueError("Label variable not found (expected y or Y).")

    labels = labels.reshape(-1)
    num_clusters = len(np.unique(labels))

    # ---------------------------
    # Load features
    # ---------------------------
    features = data["X"]
    num_views = len(features)

    num_samples, _ = features[0][0].shape

    graph_list = []
    Xlist = []

    print(f"\nDataset: {os.path.basename(mat_path)}")
    print(f"Samples: {num_samples}, Views: {num_views}, Clusters: {num_clusters}")

    # ---------------------------
    # Build graph per view
    # ---------------------------
    for v in range(num_views):
        print(f"\nBuilding graph for View {v + 1}...")

        X_v = features[v][0]
        Xlist.append(X_v)

        N, num_features = X_v.shape

        # automatic k selection
        if graph_k is None:
            k = math.ceil(np.log(N))
        else:
            k = graph_k

        G_L, _, A_v = get_sim_graph(
            X_v,
            N,
            k,
            num_features
        )

        # normalize
        S_v = normalize_graph(A_v, normalize_type)

        # connectivity check
        if check_connectivity:
            n_components, _ = connected_components(S_v)
            print(f"Connected components: {n_components}")

        if not keep_sparse:
            S_v = S_v.toarray()

        graph_list.append(S_v)

    return graph_list, Xlist, labels, num_clusters, num_views, num_samples
