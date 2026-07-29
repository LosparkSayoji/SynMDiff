import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix, coo_matrix, diags
from tqdm import tqdm


def knn_adjacency_matrix_sparse(X, k):
    X_np = X.cpu().numpy() if X.is_cuda else X.numpy()

    nbrs = NearestNeighbors(n_neighbors=k, metric='euclidean')
    nbrs.fit(X_np)

    distances, indices = nbrs.kneighbors(X_np)

    rows = []
    cols = []
    data = []

    n_samples = X.shape[0]
    for i in tqdm(range(n_samples), desc="Building adjacency matrix", unit="samples"):
        rows.extend([i] * k)
        cols.extend(indices[i])
        data.extend([1] * k)

    adj_coo = coo_matrix((data, (rows, cols)), shape=(n_samples, n_samples))

    return adj_coo


def adj_normalize(adj_coo):
    n_samples = adj_coo.shape[0]
    rows = np.concatenate([adj_coo.row, np.arange(n_samples)])
    cols = np.concatenate([adj_coo.col, np.arange(n_samples)])
    data = np.concatenate([adj_coo.data, np.ones(n_samples)])

    adj_with_self_loop = coo_matrix((data, (rows, cols)), shape=(n_samples, n_samples))

    degree = np.array(adj_with_self_loop.sum(axis=1)).flatten()
    degree_inv_sqrt = 1.0 / np.sqrt(degree)
    degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0

    D_inv_sqrt = diags(degree_inv_sqrt)

    laplacian_norm = D_inv_sqrt @ adj_with_self_loop @ D_inv_sqrt
    laplacian_norm_coo = laplacian_norm.tocoo()

    return laplacian_norm_coo


def re_features(adj, features, K):
    device = features.device
    adj = adj.to(device)

    nodes_features = torch.empty(
        features.shape[0],
        K + 1,
        features.shape[1],
        device=device
    )

    nodes_features[:, 0, :] = features
    x = features.clone()

    for i in range(K):
        x = torch.sparse.mm(adj, x)
        nodes_features[:, i + 1, :] = x

    return nodes_features