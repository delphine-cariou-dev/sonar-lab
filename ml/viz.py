"""
Représentation commune des images PPI : l'écran ROND (comme l'onglet PPI).

Les images du jeu de données sont stockées « déroulées » : tableau
[relèvement, distance] (128 faisceaux de 2,8125° × 128 cases de 62,5 m).
C'est ce que reçoit le réseau. Pour un humain, on les remet en rond :
frégate au centre, nord en haut, relèvement dans le sens des aiguilles d'une
montre, distance vers l'extérieur (0 à 8 km).
"""
from __future__ import annotations

import numpy as np

from .synth import N_BRG, N_RNG, R_IMG


def to_disk(img, npx=220):
    """[N_BRG, N_RNG] -> image carrée [npx, npx] (lignes = nord vers le haut), NaN hors du disque."""
    ax = np.linspace(-1.0, 1.0, npx)
    X, Y = np.meshgrid(ax, ax)                  # X : est, Y : nord
    r = np.hypot(X, Y)
    brg = np.degrees(np.arctan2(X, Y)) % 360.0
    ib = (brg / 360.0 * N_BRG).astype(int) % N_BRG
    ir = np.clip((r * N_RNG).astype(int), 0, N_RNG - 1)
    out = np.asarray(img, dtype=float)[ib, ir]
    out[r > 1.0] = np.nan
    return out


def disk_axis_km(npx=220):
    return np.linspace(-R_IMG / 1000.0, R_IMG / 1000.0, npx)


def bins_to_xy_km(brg_bin, rng_bin):
    """Case (relèvement, distance) -> position (est, nord) en km sur l'écran rond."""
    b = np.radians((np.asarray(brg_bin) + 0.5) * 360.0 / N_BRG)
    r = (np.asarray(rng_bin) + 0.5) * R_IMG / N_RNG / 1000.0
    return r * np.sin(b), r * np.cos(b)


def polar_to_xy_km(brg_deg, r_m):
    b = np.radians(brg_deg)
    return r_m / 1000.0 * np.sin(b), r_m / 1000.0 * np.cos(b)
