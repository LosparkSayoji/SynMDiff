import os
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.sparse import coo_matrix
from model.utils import knn_adjacency_matrix_sparse, adj_normalize, re_features
from functools import reduce
from typing import List


def scipy_coo_to_torch_sparse(adjacency, device):
    indices = torch.from_numpy(
        np.vstack((adjacency.row, adjacency.col))
    ).long().to(device)
    values = torch.from_numpy(adjacency.data).float().to(device)
    return torch.sparse_coo_tensor(
        indices,
        values,
        size=adjacency.shape,
        device=device,
    ).coalesce()


def Mv_token_generator(features, num_view, device, args):
    """
    Generate multi-view topology-enhanced token features.
    """

    features = [StandardScaler().fit_transform(matrix) for matrix in features]
    features = [torch.from_numpy(m).float().to(device) for m in features]

    knns = 10
    union_adj_filename = f"./adj_consens/{args.dataset}/union_knn_adj_k{knns}_normalized.npz"

    final_union_adj = None

    if os.path.exists(union_adj_filename):
        print(f"Loading final normalized union adjacency matrix from {union_adj_filename}")

        npz_file = np.load(union_adj_filename)
        loaded_coo_adj = coo_matrix(
            (npz_file['data'], (npz_file['row'], npz_file['col'])),
            shape=npz_file['shape']
        )

        final_union_adj = scipy_coo_to_torch_sparse(loaded_coo_adj, device)

    else:
        os.makedirs(os.path.dirname(union_adj_filename), exist_ok=True)
        print("Final union matrix not found. Calculating individual KNN matrices.")

        knn_coo_matrices: List[coo_matrix] = []

        for i, X in enumerate(features):
            print(f"Generating KNN matrix for view {i + 1} (k={knns})")
            single_knn_adj = knn_adjacency_matrix_sparse(X, k=knns)
            knn_coo_matrices.append(single_knn_adj.astype(bool))

        if not knn_coo_matrices:
            raise ValueError("Features list is empty. Cannot compute union adjacency.")

        print("Computing union (logical OR) of all KNN matrices...")
        union_matrix = reduce(lambda M1, M2: M1 + M2, knn_coo_matrices).astype(bool)

        print("Normalizing the union matrix...")
        normalized_union_adj = adj_normalize(union_matrix.tocoo())

        print(f"Saving the normalized union matrix to {union_adj_filename}")

        np.savez_compressed(
            union_adj_filename,
            row=normalized_union_adj.row,
            col=normalized_union_adj.col,
            data=normalized_union_adj.data,
            shape=normalized_union_adj.shape
        )

        final_union_adj = scipy_coo_to_torch_sparse(normalized_union_adj, device)

    print("\nProcess finished. The normalized union adjacency matrix is ready.")

    knn_list = []
    for i in range(num_view):
        knn_fea = re_features(adj=final_union_adj, features=features[i], K=args.hops)
        knn_list.append(knn_fea)

    print("knn_list shape:", [t.shape for t in knn_list])

    return knn_list
