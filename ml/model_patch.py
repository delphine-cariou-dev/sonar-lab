"""
CNN de classification des vignettes (v2) : bruit / sous-marin / épave / banc.

Entrée  : [B, 1, 32, 64]  (relèvement × distance, haute résolution)
Sortie  : [B, 4] logits

Les noyaux sont plus longs en distance (3×5) : l'information discriminante
(longueur de la coque, espacement des points brillants) est le long du faisceau.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=(3, 5), padding=(1, 2), bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, kernel_size=(3, 5), padding=(1, 2), bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2))


class PatchCNN(nn.Module):
    def __init__(self, n_classes=4, channels=(24, 48, 96), dropout=0.3):
        super().__init__()
        layers, c = [], 1
        for k in channels:
            layers.append(block(c, k))
            c = k
        self.features = nn.Sequential(*layers)                   # 32×64 -> 4×8
        self.head = nn.Sequential(nn.Linear(2 * c, 96), nn.ReLU(), nn.Dropout(dropout), nn.Linear(96, n_classes))

    def forward(self, x):
        f = self.features(x)
        g = torch.cat([f.amax(dim=(2, 3)), f.mean(dim=(2, 3))], 1)
        return self.head(g)


if __name__ == "__main__":
    m = PatchCNN()
    print(m(torch.randn(2, 1, 32, 64)).shape, sum(p.numel() for p in m.parameters()), "paramètres")
