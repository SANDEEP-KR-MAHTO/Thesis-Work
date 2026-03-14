from scipy import sparse
from scipy.sparse.linalg import eigsh
import numpy as np

def spectral_clustering(S, num_clusters):
    degrees = np.array(S.sum(axis=1)).flatten()
    degrees[degrees == 0] = 1

    D_inv_sqrt = sparse.diags(1.0 / np.sqrt(degrees))
    L = sparse.identity(S.shape[0]) - D_inv_sqrt @ S @ D_inv_sqrt

    eigvals, eigvecs = eigsh(L, k=num_clusters, which='SM')

    eigvecs = eigvecs / np.linalg.norm(eigvecs, axis=1, keepdims=True)

    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=num_clusters, n_init=20)
    labels = km.fit_predict(eigvecs)

    return labels
