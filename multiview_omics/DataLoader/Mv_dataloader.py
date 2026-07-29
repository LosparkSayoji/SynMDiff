import numpy as np
import scipy.io as scio
import torch
from collections import defaultdict
from pathlib import Path


def Mv_loadData(datasets: str, path: str):
    print(f"Loading {datasets} data...")
    data_file = Path(path).expanduser() / f"{datasets}.mat"
    if not data_file.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {data_file}. "
            "Set --data_path to the directory containing the dataset."
        )
    data = scio.loadmat(data_file)

    x_raw = data["X"][0]

    features = []
    feature_dims = []

    for feature_set in x_raw:
        feature_set = feature_set.astype("float32")

        if datasets == "100leaves":
            feature_set = feature_set.T

        features.append(feature_set)
        feature_dims.append(feature_set.shape[1])

    labels_np = data["Y"].reshape(-1).astype("int64")
    labels_np = labels_np - labels_np.min()
    num_class = len(np.unique(labels_np))
    labels = torch.from_numpy(labels_np)

    num_features_sets = len(features)

    return features, labels, feature_dims, num_features_sets, num_class


def Mv_generate_permutation(gnd, args):
    rng = np.random.RandomState(args.seed)

    gnd = gnd.cpu().numpy().astype(int)
    N = len(gnd)
    unique_labels, counts = np.unique(gnd, return_counts=True)

    train_ratio = args.train_ratio
    val_ratio = 0.1

    train_each_class_num = {
        label: max(round(c * train_ratio), 1)
        for label, c in zip(unique_labels, counts)
    }

    val_each_class_num = {
        label: max(round(c * val_ratio), 1)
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

    train_idx = torch.tensor(train_idx, dtype=torch.long)
    val_idx = torch.tensor(val_idx, dtype=torch.long)
    test_idx = torch.tensor(test_idx, dtype=torch.long)

    return train_idx, val_idx, test_idx
