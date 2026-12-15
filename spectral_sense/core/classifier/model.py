"""Baseline raw-IQ 1D CNN."""
import torch
import torch.nn as nn


def conv_block(cin, cout, k):
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, stride=2, padding=k // 2, bias=False),
        nn.BatchNorm1d(cout),
        nn.ReLU(inplace=True),
    )


class Net(nn.Module):
    """Input: x (B, 2, L) and the normalized log-scale s (B, 1).
    `s` is only used when use_scale=True."""

    def __init__(self, n_classes, use_scale=True):
        super().__init__()
        self.use_scale = use_scale
        self.trunk = nn.Sequential(
            conv_block(2, 32, 7), conv_block(32, 64, 5),
            conv_block(64, 128, 5), conv_block(128, 128, 3),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + int(use_scale), 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x, s):
        h = self.trunk(x).mean(dim=-1)
        if self.use_scale:
            h = torch.cat([h, s], dim=1)
        return self.head(h)
