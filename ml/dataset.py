"""
Dataset PyTorch des images PPI générées par ml/generate.py.

Chaque élément : (image [1, N_BRG, N_RNG] float32, étiquette float32 0/1).

Augmentation (entraînement seulement) — sans tricher avec la physique :
  * rotation : décalage circulaire en relèvement (le sonar voit sur 360°,
    la direction absolue du sous-marin n'est pas une information utile) ;
  * symétrie miroir en relèvement (bâbord / tribord).
On n'inverse PAS l'axe des distances : un écho ne « remonte » pas le temps.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PPIDataset(Dataset):
    def __init__(self, folder, augment=False):
        d = np.load(Path(folder) / "data.npz")
        self.X = d["X"]                                  # [n, N_BRG, N_RNG] float16, valeurs dans [0, 1]
        self.y = d["y"].astype(np.float32)
        self.meta = {k: d[k] for k in d.files if k not in ("X", "y")}
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].astype(np.float32)
        if self.augment:
            x = np.roll(x, np.random.randint(x.shape[0]), axis=0)
            if np.random.rand() < 0.5:
                x = x[::-1].copy()
        return torch.from_numpy(x)[None], torch.tensor(self.y[i])
