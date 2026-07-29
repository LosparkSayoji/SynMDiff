import os
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
import scipy.sparse as sp
from scipy.sparse import coo_matrix, diags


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


def adj_normalize(adj_coo):
    degree = np.array(adj_coo.sum(axis=1)).flatten()
    d_inv_sqrt = np.power(degree, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0
    D_inv_sqrt = diags(d_inv_sqrt)
    return (D_inv_sqrt @ adj_coo @ D_inv_sqrt).tocoo()


def re_features(adj, features, K):
    device = features.device
    adj = adj.to(device)

    nodes_features = torch.empty(
        features.shape[0],
        K + 1,
        features.shape[1],
        device=device,
    )

    nodes_features[:, 0, :] = features
    x = features.clone()

    for i in range(K):
        x = torch.sparse.mm(adj, x)
        nodes_features[:, i + 1, :] = x

    return nodes_features


def token_generator(feature, adjs, num_adj, device, args):
    scaler = StandardScaler()
    feature = scaler.fit_transform(feature)

    feature_tensor = torch.from_numpy(feature).float().to(device)

    adjs = [
        a.to(device) if isinstance(a, torch.Tensor)
        else torch.from_numpy(a).float().to(device)
        for a in adjs
    ]

    feature_list = [adj @ feature_tensor for adj in adjs]

    union_adj_filename = f"./adj_consens/{args.dataset}/union_adj_normalized.npz"

    final_union_adj = None

    if os.path.exists(union_adj_filename):
        print(f"Loading final normalized union adjacency matrix from {union_adj_filename}")

        npz_file = np.load(union_adj_filename)
        loaded_coo_adj = coo_matrix(
            (npz_file["data"], (npz_file["row"], npz_file["col"])),
            shape=npz_file["shape"],
        )

        final_union_adj = scipy_coo_to_torch_sparse(loaded_coo_adj, device)

    else:
        os.makedirs(os.path.dirname(union_adj_filename), exist_ok=True)
        print(f"Computing union of {len(adjs)} adjacency matrices...")

        union_adj = adjs[0].clone()
        for i in range(1, len(adjs)):
            union_adj += adjs[i]

        union_adj = (union_adj > 0).float()

        print("Normalizing the union matrix...")
        normalized_union_adj = adj_normalize(
            sp.coo_matrix(union_adj.cpu().numpy())
        )

        print(f"Saving the normalized union matrix to {union_adj_filename}")

        np.savez_compressed(
            union_adj_filename,
            row=normalized_union_adj.row,
            col=normalized_union_adj.col,
            data=normalized_union_adj.data,
            shape=normalized_union_adj.shape,
        )

        final_union_adj = scipy_coo_to_torch_sparse(normalized_union_adj, device)

    print("\nProcess finished. The final normalized union matrix is stored.")

    agg_list = []
    for i in range(num_adj):
        agg_fea = re_features(
            adj=final_union_adj,
            features=feature_list[i],
            K=args.hops,
        )
        agg_list.append(agg_fea)

    print("agg_list shape:", [t.shape for t in agg_list])

    return agg_list
