import random
import torch
from model.modules import MultiViewModel


def multi_view_collate(batch):
    batch_size = len(batch)
    num_view = len(batch[0]["feat"])
    batch_feat = []

    for v in range(num_view):
        batch_feat.append(torch.stack([sample["feat"][v] for sample in batch]))

    batch_label = torch.tensor([sample["label"] for sample in batch])
    return batch_feat, batch_label


def train_Mv(
    features,
    num_class,
    num_view,
    num_feats,
    labels,
    train_idx,
    val_idx,
    test_idx,
    args,
    device,
):
    from copy import deepcopy
    from torch.utils.data import DataLoader, Subset, Dataset
    import torch
    import torch.nn as nn
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score
    import time

    class MultiViewNodeDataset(Dataset):
        def __init__(self, feat_all, labels):
            self.feat_all = feat_all
            self.labels = labels
            self.num_samples = feat_all[0].shape[0]

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            feat_list = [feat[idx] for feat in self.feat_all]
            label = self.labels[idx]
            return {"feat": feat_list, "label": label}

    def build_loaders(feat_all, labels, train_idx, val_idx, test_idx, batch_size):
        dataset = MultiViewNodeDataset(feat_all, labels)

        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)
        test_subset = Subset(dataset, test_idx)

        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=multi_view_collate,
        )

        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=multi_view_collate,
        )

        test_loader = DataLoader(
            test_subset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=multi_view_collate,
        )

        return train_loader, val_loader, test_loader

    if args.rep_num > 1:
        args.seed = np.random.randint(100000)

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True

    train_loader, val_loader, test_loader = build_loaders(
        features, labels, train_idx, val_idx, test_idx, args.batch_size
    )

    feat_dims = [feat_dim for feat_dim in num_feats]
    model = MultiViewModel(
        feat_dims=feat_dims,
        class_dim=num_class,
        num_view=num_view,
        args=args,
    )
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_epoch = 0
    best_weights = None

    t1 = time.time()

    for epoch in range(args.num_epochs):
        t = time.time()
        model.train()

        all_preds = []
        all_labels = []
        total_loss = 0.0

        for batch_idx, (batch_feat, batch_label) in enumerate(train_loader):
            batch_label = batch_label.to(device)
            optimizer.zero_grad()

            logits = model(batch_feat)
            loss = criterion(logits, batch_label)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_label.size(0)

            preds = logits.argmax(dim=1).detach().cpu().numpy()
            all_preds.append(preds)
            all_labels.append(batch_label.detach().cpu().numpy())

        train_loss = total_loss / len(train_loader.dataset)
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        train_acc = accuracy_score(all_labels, all_preds) * 100
        train_f1 = f1_score(all_labels, all_preds, average="macro") * 100

        if args.fastmode:
            best_epoch = epoch
            print(
                f"Epoch {epoch}: Train-> Loss: {train_loss:.4f}, "
                f"Acc: {train_acc:.2f}, F1: {train_f1:.2f} "
                f"Time: {time.time() - t:.2f}s"
            )
            continue

        model.eval()
        val_total_loss = 0.0
        val_preds = []
        val_labels = []

        with torch.no_grad():
            for batch_idx, (batch_feat, batch_label) in enumerate(val_loader):
                batch_label = batch_label.to(device)

                logits = model(batch_feat)
                val_loss = criterion(logits, batch_label)

                val_total_loss += val_loss.item() * batch_label.size(0)

                preds = logits.argmax(dim=1).detach().cpu().numpy()
                val_preds.append(preds)
                val_labels.append(batch_label.detach().cpu().numpy())

        val_loss = val_total_loss / len(val_loader.dataset)
        val_preds = np.concatenate(val_preds)
        val_labels = np.concatenate(val_labels)

        val_acc = accuracy_score(val_labels, val_preds) * 100
        val_f1 = f1_score(val_labels, val_preds, average="macro") * 100

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())

        print(
            f"Epoch {epoch}: Train-> Loss: {train_loss:.4f}, Acc: {train_acc:.2f}, "
            f"F1: {train_f1:.2f} | Val-> Loss: {val_loss:.4f}, Acc: {val_acc:.2f}, "
            f"F1: {val_f1:.2f}  Time: {time.time() - t:.2f}s"
        )

    if best_weights is not None:
        model.load_state_dict(best_weights)

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_idx, (batch_feat, batch_label) in enumerate(test_loader):
            batch_label = batch_label.to(device)
            logits = model(batch_feat)

            preds = logits.argmax(dim=1).detach().cpu().numpy()
            all_preds.append(preds)
            all_labels.append(batch_label.detach().cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    test_acc = accuracy_score(all_labels, all_preds) * 100
    test_f1 = f1_score(all_labels, all_preds, average="macro") * 100

    print(
        f" Final Test -> Best Epoch: {best_epoch}, Acc: {test_acc:.2f}%, F1: {test_f1:.2f}%"
    )
    print(f"Total training and evaluation time: {time.time() - t1:.2f}s")

    return test_acc, test_f1, best_epoch
