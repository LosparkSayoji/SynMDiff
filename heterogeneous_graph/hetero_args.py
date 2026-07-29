import argparse


def parameter_parser():
    parser = argparse.ArgumentParser(
        description="SynMDiff for heterogeneous graph node classification."
    )

    parser.add_argument('--dataset', type=str, default="freebase", help='Dataset to use.')
    # TODO: replace with your dataset path
    parser.add_argument(
        '--data_path',
        type=str,
        default="D:/Lab/dataset/heterogeneous datasets",
        help='Directory containing <dataset>.mat files.',
    )
    parser.add_argument('--rep_num', type=int, default=5, help='Number of rep.')
    parser.add_argument('--num_epochs', type=int, default=200, help='Number of epochs to train.')
    parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate.')
    parser.add_argument('--hops', type=int, default=3, help='k hops for local propagation.')

    parser.add_argument('--num_heads', type=int, default=4, help='Number of transformer multi-head att.')
    parser.add_argument('--mlp_dim', type=int, default=512, help='hidden dim of multi-view mlp')
    parser.add_argument('--hid_dim', type=int, default=128, help='hidden dim of transformer')
    parser.add_argument('--ffn_dim', type=int, default=256, help='ffn dim of transformer')
    parser.add_argument('--mlp_dropout_rate', type=float, default=0.2, help='Dropout rate (1 - keep probability).')
    parser.add_argument('--attention_dropout_rate', type=float, default=0.2, help='Dropout rate (1 - keep probability).')
    parser.add_argument('--CLS_dropout_rate', type=float, default=0.2, help='Dropout rate (1 - keep probability).')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay (L2 loss on parameters).')

    parser.add_argument('--batch_size', type=int, default=128, help='batch_size')
    parser.add_argument('--train_ratio', type=float, default=0.2, help='train_ratio')
    parser.add_argument('--no-cuda', action='store_true', default=False, help='Disables CUDA training.')
    parser.add_argument(
        '--fastmode',
        action='store_true',
        default=False,
        help='Skip validation during training and use the final epoch model.',
    )
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--res_path', type=str, default="./results/", help='Directory to save experimental results.')
    parser.add_argument('--device', type=str, default="0", help='gpu')

    args = parser.parse_args()
    return args
