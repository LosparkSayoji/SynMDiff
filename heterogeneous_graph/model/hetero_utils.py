import torch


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