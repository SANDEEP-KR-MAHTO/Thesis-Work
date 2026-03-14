import numpy as np
import torch
from sklearn import metrics
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from scipy.optimize import linear_sum_assignment  # updated import


def cal_purity(true_label, pred_label):
    contingency_matrix = metrics.cluster.contingency_matrix(true_label, pred_label)
    return np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix)


def hungarian_match(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size

    unique_true = np.unique(y_true)
    unique_pred = np.unique(y_pred)
    K = max(np.max(unique_true), np.max(unique_pred)) + 1

    W = np.zeros((K, K), dtype=np.int64)

    for i in range(y_pred.size):
        W[y_pred[i], y_true[i]] += 1

    row_ind, col_ind = linear_sum_assignment(W.max() - W)
    return sum(W[i, j] for i, j in zip(row_ind, col_ind)) / y_pred.size


def evaluate_clustering(labels, q, is_hard=False):
    # ---- Convert labels to numpy ----
    if isinstance(labels, torch.Tensor):
        y_true = labels.detach().cpu().numpy()
    else:
        y_true = np.asarray(labels)

    # ---- Convert predictions to numpy ----
    if is_hard:
        # q is already labels
        if isinstance(q, torch.Tensor):
            y_pred = q.detach().cpu().numpy()
        else:
            y_pred = np.asarray(q)
    else:
        # q is soft assignment (e.g., DDC output)
        if isinstance(q, torch.Tensor):
            y_pred = q.argmax(1).detach().cpu().numpy()
        else:
            y_pred = np.asarray(q).argmax(1)

    acc = hungarian_match(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    purity = cal_purity(y_true, y_pred)

    return acc, nmi, ari, purity
