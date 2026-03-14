# graphs/get_sim_graph.py

import numpy as np
from scipy.spatial import distance
from scipy.sparse import coo_matrix, csr_matrix, lil_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
import time


def bi_means_devide(X, X_indices, k, P, centroids, farthest_points1, farthest_points2):
    N = len(X_indices)
    X_partition = X[X_indices]

    if N > k:  # base condition
        X_indices_arr = np.array(X_indices)
        center = X_partition.mean(axis=0)

        # closest point to center
        dist = distance.cdist([center], X_partition)
        c_index = dist[0].argmin()

        # farthest from c
        dist = distance.cdist([X_partition[c_index]], X_partition)
        p_index = dist[0].argmax()

        # farthest from p
        dist = distance.cdist([X_partition[p_index]], X_partition)
        q_index = dist[0].argmax()

        # partition into two sub-sets
        dist = distance.cdist(X_partition, [X_partition[p_index], X_partition[q_index]])
        min_idx = dist.argmin(axis=1)

        p_set = np.where(min_idx == 0)[0]
        q_set = np.where(min_idx == 1)[0]

        bi_means_devide(X, X_indices_arr[p_set], k, P, centroids, farthest_points1, farthest_points2)
        bi_means_devide(X, X_indices_arr[q_set], k, P, centroids, farthest_points1, farthest_points2)

    else:
        P.append(X_indices.tolist())

        # finding representative points
        center = X_partition.mean(axis=0)

        dist = distance.cdist([center], X_partition)
        p_index = dist[0].argmax()

        dist = distance.cdist([X_partition[p_index]], X_partition)
        q_index = dist[0].argmax()

        dist = distance.cdist(X_partition, [X_partition[p_index], X_partition[q_index]])
        min_idx = dist.argmin(axis=1)

        p_set = np.where(min_idx == 0)[0]
        q_set = np.where(min_idx == 1)[0]

        X_p = X_partition[p_set]
        X_q = X_partition[q_set]

        centroids.append(center)

        if len(p_set) == 0:
            farthest_points1.append(center)
        else:
            farthest_points1.append(X_p.mean(axis=0))

        if len(q_set) == 0:
            farthest_points2.append(center)
        else:
            farthest_points2.append(X_q.mean(axis=0))


def get_sim_graph(X, N, k, num_features, num_rounds_neighbors=2, num_rounds=2):
    # partitioning and representative points
    P = []
    centroids = []
    farthest_points1 = []
    farthest_points2 = []
    vertices = np.arange(N, dtype=int)

    t1 = time.process_time()

    bi_means_devide(X, vertices, k, P, centroids, farthest_points1, farthest_points2)
    n = len(centroids)

    farthest_points1_arr = np.array(farthest_points1)
    farthest_points2_arr = np.array(farthest_points2)
    centroids_arr = np.array(centroids)

    R = np.hstack((centroids_arr, farthest_points1_arr, farthest_points2_arr)) # representative points od each partition
    R = R.reshape((R.shape[0], 3, R.shape[1] // 3))

    print( "Partitioning",  time.process_time() - t1 )

    t2 = time.process_time()

    # computing neighboring partitions
    cen_distances = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dist_arr = distance.cdist(R[i], R[j])
            d = dist_arr.min()
            d_index = dist_arr.argmin()
            cen_distances[i][j] = d
            cen_distances[j][i] = d

    _MST_CEN_1 = coo_matrix(minimum_spanning_tree(cen_distances))
    cen_distances[_MST_CEN_1.row, _MST_CEN_1.col] = 0
    cen_distances[_MST_CEN_1.col, _MST_CEN_1.row] = 0
    Edges_single =  _MST_CEN_1.data
    MST1 = np.hstack(( _MST_CEN_1.row.reshape(n - 1, 1), _MST_CEN_1.col.reshape(n - 1, 1) ))

    try:
        _MST_CEN_2 = coo_matrix(minimum_spanning_tree(cen_distances))
        Edges_single =  _MST_CEN_2.data
        MST2 = np.hstack(( _MST_CEN_2.row.reshape(n - 1, 1), _MST_CEN_2.col.reshape(n - 1, 1) ))

        NP = np.concatenate((MST1, MST2)) # neighboring partitions
    except:
        NP = MST1

    print( "Neighboring Partitions",  time.process_time() - t2 )

    t3 = time.process_time()


    G_L = lil_matrix((N, N))

    # computing IPM for each neighboring partitions
    for subset_pairs in NP:
        i, j = subset_pairs[0], subset_pairs[1]
        subset_i, subset_j = P[i], P[j]

        subset = np.array(subset_i + subset_j)
        _n = len(subset)
        X_s = X[subset]

        D = distance.cdist(X_s, X_s)

        MST1 = coo_matrix(minimum_spanning_tree(D))
        MST_1_weights = MST1.data
        # print(subset, MST1.row)
        # print(subset[MST1.row])
        D[MST1.row, MST1.col] = 0
        D[MST1.col, MST1.row] = 0
        MST1 = np.hstack(( subset[MST1.row].reshape(_n - 1, 1), subset[MST1.col].reshape(_n - 1, 1) ))

        try:
            MST2 = coo_matrix(minimum_spanning_tree(D))
            MST_2_weights = MST2.data
            MST2 = np.hstack(( subset[MST2.row].reshape(_n - 1, 1), subset[MST2.col].reshape(_n - 1, 1) ))
            IPM = np.concatenate((MST1, MST2)) # Inter-partition MST
            IPM_weights = np.concatenate((MST_1_weights, MST_2_weights))
        except:
            # print(_i, "graph disconnected")
            IPM = MST1
            IPM_weights = MST_1_weights

        G_L[IPM[:, 0], IPM[:, 1]] = IPM_weights
        G_L[IPM[:, 1], IPM[:, 0]] = IPM_weights

    print( "NG",  time.process_time() - t3 )

    t4 = time.process_time()


    # 2-rounds MST
    MST1 = coo_matrix(minimum_spanning_tree(G_L))
    MST1_weights = MST1.data
    G_L[MST1.row, MST1.col] = 0
    G_L[MST1.col, MST1.row] = 0
    G_L = csr_matrix(G_L)
    G_L.eliminate_zeros()
    MST1 = np.hstack(( MST1.row.reshape(N - 1, 1), MST1.col.reshape(N - 1, 1) ))

    try:
        MST2 = coo_matrix(minimum_spanning_tree(G_L))
        MST2_weights = MST2.data
        MST2 = np.hstack(( MST2.row.reshape(N - 1, 1), MST2.col.reshape(N - 1, 1) ))
        MST_2 = np.concatenate((MST1, MST2)) # neighboring partitions
        MST_2_weights = np.concatenate((MST1_weights, MST2_weights))
    except:
        # print("LNG graph disconnected")
        MST_2 = MST1
        MST_2_weights = MST1_weights

    
    # computing similarity adjacency matrix using Gaussian kernel
    A = lil_matrix((N, N))

    # choose sigma automatically from distances (can tune later)
    sigma = np.mean(MST_2_weights)

    # convert MST distances to Gaussian similarity
    sim_weights = np.exp(-(MST_2_weights ** 2) / (2 * sigma ** 2))

    A[MST_2[:, 0], MST_2[:, 1]] = sim_weights
    A[MST_2[:, 1], MST_2[:, 0]] = sim_weights
    A = csr_matrix(A)


    print( "SG",  time.process_time() - t4 )


    return G_L, MST_2, A