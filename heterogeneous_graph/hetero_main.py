import os
os.environ["OMP_NUM_THREADS"] = "1"

from warnings import simplefilter
import numpy as np
import torch
import datetime
from DataLoader.hetero_dataloader import LoadHeteroData, generate_permutation
from hetero_args import parameter_parser
from model.hetero_pre_process import token_generator
from model.train_Mv import train_Mv

simplefilter(action="ignore", category=FutureWarning)


def setup_device(args):
    use_cuda = (not args.no_cuda) and torch.cuda.is_available()
    if args.device == "cpu":
        return torch.device("cpu")
    return torch.device(f"cuda:{args.device}" if use_cuda else "cpu")


def run_classification(
    knn_list,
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
    acc_list, f1_list, best_epoch_list = [], [], []

    for rep in range(args.rep_num):
        print(f"\n=== Repetition {rep + 1} ===")

        acc, f1, best_epoch = train_Mv(
            knn_list,
            num_class,
            num_view,
            num_feats,
            labels,
            train_idx,
            val_idx,
            test_idx,
            args,
            device,
        )

        acc_list.append(acc)
        f1_list.append(f1)
        best_epoch_list.append(best_epoch)

    print("\nOptimization Finished!")
    print(f"Accuracy mean= {np.mean(acc_list):.4f}, std= {np.std(acc_list):.4f}")
    print(f"F1 mean= {np.mean(f1_list):.4f}, std= {np.std(f1_list):.4f}")

    os.makedirs(args.res_path, exist_ok=True)
    result_file = os.path.join(args.res_path, f"{args.dataset}.txt")

    with open(result_file, "a", encoding="utf-8") as f:
        f.write(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
        f.write(
            f"dataset: {args.dataset} | rep_num: {args.rep_num} | train_ratio: {args.train_ratio}\n"
        )
        f.write(
            f"lr: {args.lr} | epochs: {args.num_epochs} | mlp_dim:{args.mlp_dim} | hidden_dim: {args.hid_dim} | ffn_dim: {args.ffn_dim} | "
            f"n_heads: {args.num_heads} | mlp_dropout_rate: {args.mlp_dropout_rate} | attention_dropout_rate: {args.attention_dropout_rate} | weight_decay: {args.weight_decay}\n"
        )
        f.write(f"hops: {args.hops} | CLS_drop:{args.CLS_dropout_rate} \n")
        f.write(f"best_epoch: {best_epoch_list}\n")
        f.write(f"ACC_mean: {np.mean(acc_list):.4f} | ACC_std: {np.std(acc_list):.4f}\n")
        f.write(f"F1_mean: {np.mean(f1_list):.4f} | F1_std: {np.std(f1_list):.4f}\n")
        f.write("----------------------------------------------------------------------------\n")


def main():
    args = parameter_parser()
    device = setup_device(args)

    feature, adjs, labels, num_adj, num_class = LoadHeteroData(
        args.dataset,
        args.data_path,
    )

    feat_dim = feature.shape[1]
    num_feats = [feat_dim] * num_adj

    print(f"Dataset loaded: num_adj={num_adj}, num_class={num_class}")

    train_idx, val_idx, test_idx = generate_permutation(labels, args)
    agg_list = token_generator(feature, adjs, num_adj, device, args)

    run_classification(
        agg_list,
        num_class,
        num_adj,
        num_feats,
        labels,
        train_idx,
        val_idx,
        test_idx,
        args,
        device,
    )


if __name__ == "__main__":
    main()
