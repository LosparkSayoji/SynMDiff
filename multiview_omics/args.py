import argparse


def parameter_parser():
    parser = argparse.ArgumentParser(
        description="SynMDiff for multi-view and multi-omics classification."
    )

    parser.add_argument('--dataset', type=str, default="scene15",
                        help='Dataset name.')
    # TODO: replace with your dataset path
    parser.add_argument('--data_path', type=str, default="D:/Lab/dataset/multiview datasets/",
                        help='Directory containing <dataset>.mat files.')
    parser.add_argument('--rep_num', type=int, default=5,
                        help='Number of repeated runs for statistical evaluation.')
    parser.add_argument('--train_ratio', type=float, default=0.1,
                        help='Proportion of labeled training data.')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Mini-batch size.')

    parser.add_argument('--num_epochs', type=int, default=200,
                        help='Number of training epochs.')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Learning rate.')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay (L2 regularization).')

    parser.add_argument('--hops', type=int, default=3,
                        help='Number of propagation hops (typically 1–7).')

    parser.add_argument('--num_heads', type=int, default=4,
                        help='Number of attention heads in the transformer.')
    parser.add_argument('--mlp_dim', type=int, default=512,
                        help='Hidden dimension of the multi-view MLP.')
    parser.add_argument('--hid_dim', type=int, default=128,
                        help='Hidden dimension of the transformer.')
    parser.add_argument('--ffn_dim', type=int, default=256,
                        help='Feed-forward network dimension in the transformer.')

    parser.add_argument('--mlp_dropout_rate', type=float, default=0.2,
                        help='Dropout rate applied to MLP layers.')
    parser.add_argument('--attention_dropout_rate', type=float, default=0.2,
                        help='Dropout rate for attention layers.')
    parser.add_argument('--CLS_dropout_rate', type=float, default=0.2,
                        help='Dropout rate for CLS token.')

    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed.')
    parser.add_argument('--device', type=str, default="0",
                        help='GPU device index (e.g., "0"), or "cpu".')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='Disable CUDA and use CPU only.')
    parser.add_argument('--fastmode', action='store_true', default=False,
                        help='Skip validation during training and use the final epoch model.')

    parser.add_argument('--res_path', type=str, default="./results/",
                        help='Directory to save experimental results.')

    args = parser.parse_args()
    return args
