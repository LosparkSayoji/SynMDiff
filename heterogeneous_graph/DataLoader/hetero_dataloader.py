import scipy.io as scio
import numpy as np
import torch
from collections import defaultdict
from pathlib import Path


def adj_preprocess(adj):
    adj = adj.toarray()

    if not isinstance(adj, torch.Tensor):
        adj = torch.from_numpy(adj).float()

    adj = (adj + adj.T) / 2.0
    adj = adj + torch.eye(adj.shape[0], device=adj.device)

    row_sum = torch.sum(adj, dim=1)
    d_inv_sqrt = torch.pow(row_sum, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)

    return d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt


def LoadHeteroData(datasets, path):
    print(f"loading {datasets} data...")
    data_file = Path(path).expanduser() / f"{datasets}.mat"
    if not data_file.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {data_file}. "
            "Set --data_path to the directory containing the dataset."
        )
    data = scio.loadmat(data_file)

    feature = torch.from_numpy(data["X"]).float()

    raw_adj = data["adj"]
    num_adj = raw_adj.shape[1]
    adjs = [adj_preprocess(raw_adj[0, i].astype("float32")) for i in range(num_adj)]

    labels = data["Y"].flatten().astype("int64")
    labels = labels - labels.min()
    num_class = len(np.unique(labels))
    labels = torch.from_numpy(labels)

    return feature, adjs, labels, num_adj, num_class


def generate_permutation(gnd, args):
    rng = np.random.RandomState(args.seed)

    if torch.is_tensor(gnd):
        gnd = gnd.cpu().numpy().astype(int)
    else:
        gnd = np.array(gnd).astype(int)

    N = len(gnd)
    unique_labels, counts = np.unique(gnd, return_counts=True)

    train_ratio = args.train_ratio
    val_ratio = (1.0 - train_ratio) / 2.0

    train_each_class_num = {
        label: max(int(c * train_ratio), 1)
        for label, c in zip(unique_labels, counts)
    }

    val_each_class_num = {
        label: max(int(c * val_ratio), 1)
        for label, c in zip(unique_labels, counts)
    }

    indices = rng.permutation(N)

    train_idx, val_idx, test_idx = [], [], []
    train_counter = defaultdict(int)
    val_counter = defaultdict(int)

    for idx in indices:
        label = gnd[idx]

        if train_counter[label] < train_each_class_num[label]:
            train_counter[label] += 1
            train_idx.append(idx)
        elif val_counter[label] < val_each_class_num[label]:
            val_counter[label] += 1
            val_idx.append(idx)
        else:
            test_idx.append(idx)

    return (
        torch.tensor(train_idx, dtype=torch.long),
        torch.tensor(val_idx, dtype=torch.long),
        torch.tensor(test_idx, dtype=torch.long),
    )
