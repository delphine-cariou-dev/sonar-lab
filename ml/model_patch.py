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

    def forward(self, x=None, **_):
        f = self.features(x)
        g = torch.cat([f.amax(dim=(2, 3)), f.mean(dim=(2, 3))], 1)
        return self.head(g)


if __name__ == "__main__":
    m = PatchCNN()
    print(m(torch.randn(2, 1, 32, 64)).shape, sum(p.numel() for p in m.parameters()), "paramètres")


class FusionCNN(nn.Module):
    """v3 : fusion de plusieurs entrées, au choix (inputs) :
      ppi   : vignette PPI [B, 1, 32, 64]  -> branche convolutive
      sas   : vignette SAS [B, 1, 64, 64]  -> branche convolutive
      depth : 3 nombres [B, 3] (profondeur estimée, fond, hauteur au-dessus du fond) -> petit MLP
    Les vecteurs de chaque branche sont concaténés (fusion tardive, *late fusion*) puis classés en 4.
    Entraîner avec ppi seul, ppi+sas, ppi+sas+depth permet de mesurer ce qu'apporte chaque source
    (étude d'ablation)."""

    def __init__(self, inputs=("ppi", "sas", "depth"), n_classes=4, dropout=0.3):
        super().__init__()
        self.inputs = tuple(inputs)
        dim = 0
        if "ppi" in self.inputs:
            self.ppi = nn.Sequential(block(1, 24), block(24, 48), block(48, 96))
            dim += 2 * 96
        if "sas" in self.inputs:
            self.sas = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 96))
            dim += 2 * 96
        if "depth" in self.inputs:
            self.depth = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
            dim += 32
        self.head = nn.Sequential(nn.Linear(dim, 96), nn.ReLU(), nn.Dropout(dropout), nn.Linear(96, n_classes))

    @staticmethod
    def _pool(f):
        return torch.cat([f.amax(dim=(2, 3)), f.mean(dim=(2, 3))], 1)

    def forward(self, ppi=None, sas=None, depth=None):
        parts = []
        if "ppi" in self.inputs:
            parts.append(self._pool(self.ppi(ppi)))
        if "sas" in self.inputs:
            parts.append(self._pool(self.sas(sas)))
        if "depth" in self.inputs:
            parts.append(self.depth(depth))
        return self.head(torch.cat(parts, 1))


def build_model(config):
    """Recrée le modèle d'un checkpoint (v2 : PatchCNN, v3 : FusionCNN)."""
    if config.get("model") == "FusionCNN":
        return FusionCNN(inputs=config["inputs"])
    return PatchCNN()


def model_inputs(model, X=None, S=None, F=None):
    """Arguments à passer au modèle selon son type (tenseurs déjà sur le bon appareil)."""
    if isinstance(model, FusionCNN):
        return dict(ppi=X, sas=S, depth=F)
    return dict(x=X)
