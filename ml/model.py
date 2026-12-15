"""
Petit CNN de classification « sous-marin présent ? » sur une image PPI polaire.

Entrée  : [B, 1, N_BRG, N_RNG]  (relèvement × distance)
Sortie  : [B] logit (avant sigmoïde)

Particularité : le relèvement est un axe CIRCULAIRE (0° = 360°). On utilise un
padding circulaire sur cet axe, et un padding par zéros sur l'axe des distances.
Ainsi un écho à 359° « voit » ses voisins à 0°, comme sur l'écran rond.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CircConv(nn.Module):
    """Conv 3×3 + BatchNorm + ReLU, padding circulaire en relèvement, zéros en distance."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(c_out)

    def forward(self, x):
        x = F.pad(x, (0, 0, 1, 1), mode="circular")   # (dernière dim : distance, avant-dernière : relèvement)
        x = F.pad(x, (1, 1, 0, 0), mode="constant", value=0.0)
        return F.relu(self.bn(self.conv(x)))


class SonarCNN(nn.Module):
    def __init__(self, channels=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        layers, c = [], 1
        for k in channels:
            layers += [CircConv(c, k), CircConv(k, k), nn.MaxPool2d(2)]
            c = k
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(2 * c, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):
        f = self.features(x)                                         # [B, C, H/16, W/16]
        g = torch.cat([f.amax(dim=(2, 3)), f.mean(dim=(2, 3))], 1)   # max + moyenne globales
        return self.head(g).squeeze(1)


if __name__ == "__main__":
    m = SonarCNN()
    x = torch.randn(4, 1, 128, 128)
    print(m(x).shape, sum(p.numel() for p in m.parameters()), "paramètres")
