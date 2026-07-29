import os
import datetime
from warnings import simplefilter
import numpy as np
import torch
from DataLoader.Mv_dataloader import Mv_loadData, Mv_generate_permutation
from args import parameter_parser
from model.pre_process import Mv_token_generator
from model.train_Mv import train_Mv

os.environ["OMP_NUM_THREADS"] = "1"
simplefilter(action="ignore", category=FutureWarning)


def setup_device(args):
    use_cuda = (not args.no_cuda) and torch.cuda.is_available()
    if args.device == "cpu":
        return torch.device("cpu")
    return torch.device(f"cuda:{args.device}" if use_cuda else "cpu")


def run_experiments(knn_list, meta_info, splits, args, device):
    acc_results, f1_results, best_epochs = [], [], []

    for run_id in range(args.rep_num):
        print(f"\n=== Run {run_id + 1}/{args.rep_num} ===")

        acc, f1, best_epoch = train_Mv(
            knn_list,
            meta_info["num_class"],
            meta_info["num_view"],
            meta_info["num_feats"],
            meta_info["labels"],
            splits["train"],
            splits["val"],
            splits["test"],
            args,
            device,
        )

        acc_results.append(acc)
        f1_results.append(f1)
        best_epochs.append(best_epoch)

    summarize_results(acc_results, f1_results)
    save_results(acc_results, f1_results, best_epochs, args)


def summarize_results(acc_list, f1_list):
    print("\nOptimization Finished!")
    print(f"Accuracy: mean={np.mean(acc_list):.4f}, std={np.std(acc_list):.4f}")
    print(f"F1 Score: mean={np.mean(f1_list):.4f}, std={np.std(f1_list):.4f}")


def save_results(acc_list, f1_list, best_epochs, args):
    os.makedirs(args.res_path, exist_ok=True)
    result_path = os.path.join(args.res_path, f"{args.dataset}.txt")

    with open(result_path, "a", encoding="utf-8") as f:
        f.write(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
        f.write(
            f"dataset: {args.dataset} | rep_num: {args.rep_num} | train_ratio: {args.train_ratio}\n"
        )
        f.write(
            f"lr: {args.lr} | epochs: {args.num_epochs} | "
            f"mlp_dim: {args.mlp_dim} | hidden_dim: {args.hid_dim} | ffn_dim: {args.ffn_dim} | "
            f"n_heads: {args.num_heads} | mlp_dropout: {args.mlp_dropout_rate} | "
            f"attn_dropout: {args.attention_dropout_rate} | weight_decay: {args.weight_decay}\n"
        )
        f.write(f"hops: {args.hops} | cls_dropout: {args.CLS_dropout_rate}\n")
        f.write(f"best_epoch: {best_epochs}\n")
        f.write(f"ACC_mean: {np.mean(acc_list):.4f} | ACC_std: {np.std(acc_list):.4f}\n")
        f.write(f"F1_mean: {np.mean(f1_list):.4f} | F1_std: {np.std(f1_list):.4f}\n")
        f.write("------------------------------------------------------------\n")


def load_dataset(args):
    features, labels, num_feats, num_view, num_class = Mv_loadData(
        args.dataset,
        args.data_path,
    )

    print(
        f"Dataset loaded | Views: {num_view} | Features: {num_feats} | Classes: {num_class}"
    )

    return {
        "features": features,
        "labels": labels,
        "num_feats": num_feats,
        "num_view": num_view,
        "num_class": num_class,
    }


def prepare_splits(labels, args):
    train_idx, val_idx, test_idx = Mv_generate_permutation(labels, args)
    return {"train": train_idx, "val": val_idx, "test": test_idx}


def main():
    args = parameter_parser()
    device = setup_device(args)

    data = load_dataset(args)
    splits = prepare_splits(data["labels"], args)

    knn_list = Mv_token_generator(
        data["features"],
        data["num_view"],
        device,
        args,
    )
    run_experiments(knn_list, data, splits, args, device)


if __name__ == "__main__":
    main()
