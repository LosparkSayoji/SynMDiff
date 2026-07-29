import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiViewModel(nn.Module):
    def __init__(self, feat_dims, class_dim, num_view, args):
        """
        Multi-view classification model.
        """
        super().__init__()
        self.feat_dims = feat_dims
        self.class_dim = class_dim
        self.num_view = num_view
        self.args = args

        self.init_mlp = InitMultiviewMLP(
            in_dims=self.feat_dims,
            mlp_dim=self.args.mlp_dim,
            hid_dim=self.args.hid_dim,
            dropout=self.args.mlp_dropout_rate
        )

        self.cls = nn.Parameter(torch.randn(1, 1, self.args.hid_dim) * 0.02)

        self.cls_fuse_mlp = nn.Linear(self.args.hid_dim * 2, self.args.hid_dim)
        self.cls_token_dropout = nn.Dropout(self.args.CLS_dropout_rate)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.args.hid_dim,
            nhead=self.args.num_heads,
            dim_feedforward=self.args.ffn_dim,
            dropout=self.args.attention_dropout_rate,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.out_layer = nn.Linear(self.args.hid_dim, class_dim)

    def forward(self, feat_list):
        """
        Forward pass.
        """
        batch_size = feat_list[0].size(0)

        feat = self.init_mlp(feat_list)

        cls = self.cls.expand(batch_size, -1, -1)

        feat_mean = feat.mean(dim=1, keepdim=True)

        cls_input = torch.cat([cls, feat_mean], dim=-1)
        cls_final = self.cls_fuse_mlp(cls_input)
        cls_final = self.cls_token_dropout(cls_final)

        feat = torch.cat([cls_final, feat], dim=1)

        feat = F.layer_norm(feat, feat.shape[-1:])

        feat_encoded = self.encoder(feat)

        feat_token = feat_encoded[:, 0, :]

        logits = self.out_layer(feat_token)

        return logits


class InitMultiviewMLP(nn.Module):
    def __init__(self, in_dims, mlp_dim, hid_dim, dropout):
        """
        View-specific MLP projector.
        """
        super().__init__()
        self.num_views = len(in_dims)
        self.hid_dim = hid_dim
        self.mlp_dim = mlp_dim

        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, self.mlp_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.mlp_dim, self.hid_dim),
            )
            for in_dim in in_dims
        ])

    def forward(self, feat_list):
        """
        Forward pass.
        """
        feat_out = []

        for v in range(self.num_views):
            x = feat_list[v]
            B, L, D = x.shape

            x_flat = x.view(B * L, D)
            out = self.mlps[v](x_flat)

            out = out.view(B, L, self.hid_dim)
            feat_out.append(out)

        out = torch.cat(feat_out, dim=1)
        return out