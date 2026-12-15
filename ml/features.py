"""
Référence « classique » : classification par caractéristiques choisies à la main
(ce qu'un opérateur sonar regarde), puis régression logistique (numpy pur).

Caractéristiques extraites de chaque vignette (RSB en dB) :
  1. niveau crête
  2. longueur de l'écho en distance (m) : cases au-dessus de (crête − 10 dB) sur le faisceau le plus fort
  3. étalement en distance de l'énergie (écart-type pondéré, m)
  4. nombre de points brillants le long du faisceau (maxima locaux > crête − 12 dB)
  5. étendue en relèvement (faisceaux au-dessus de crête − 6 dB)
  6. nombre de cases au-dessus de 6 dB (surface « allumée »)
Comparer ce classifieur au CNN répond à la question d'entretien :
« le deep learning apporte-t-il quelque chose par rapport à des descripteurs experts ? »
"""
from __future__ import annotations

import numpy as np

from .patches import P_DR, from_unit

NAMES = ["crête (dB)", "longueur (m)", "étalement (m)", "points brillants", "étendue relèvement (°)",
         "surface allumée"]


def extract(X):
    F = np.zeros((len(X), len(NAMES)))
    for i, x in enumerate(X):
        db = from_unit(x)
        b, r = np.unravel_index(np.argmax(db), db.shape)
        peak = db[b, r]
        line = db[b]
        above = np.nonzero(line > peak - 10)[0]
        length = (above.max() - above.min() + 1) * P_DR if len(above) else 0.0
        p = np.clip(10 ** (line / 10) - 1, 0, None)
        pos = np.arange(len(line)) * P_DR
        spread = np.sqrt(np.sum(p * (pos - np.sum(p * pos) / max(p.sum(), 1e-9)) ** 2) / max(p.sum(), 1e-9))
        lm = (line[1:-1] > line[:-2]) & (line[1:-1] >= line[2:]) & (line[1:-1] > peak - 12)
        col = db[:, r]
        F[i] = [peak, length, spread, lm.sum(), np.sum(col > peak - 6), np.sum(db > 6)]
    return F


def _expand(Z):
    """Caractéristiques + leurs carrés : permet des règles « ni trop court, ni trop long »."""
    return np.hstack([Z, Z ** 2])


class Logistic:
    """Régression logistique binaire (sous-marin contre le reste) sur caractéristiques et carrés."""

    def fit(self, F, y, epochs=1500, lr=0.2, l2=1e-3):
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-9
        Z = _expand((F - self.mu) / self.sd)
        self.w = np.zeros(Z.shape[1])
        self.b = 0.0
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-(Z @ self.w + self.b)))
            g = p - y
            self.w -= lr * (Z.T @ g / len(y) + l2 * self.w)
            self.b -= lr * g.mean()
        return self

    def predict(self, F):
        return 1 / (1 + np.exp(-(_expand((F - self.mu) / self.sd) @ self.w + self.b)))
