"""
Rendu des écrans sonar (v2) : écran complet grossier et vignettes haute résolution.

Un seul moteur de rendu pour les deux échelles :
  * chaque point brillant (relèvement, distance, puissance) reçoit une phase
    aléatoire, le gain aller-retour du faisceau (gaussien, -3 dB à ±bw_h/2),
    et l'étalement en distance du filtre adapté (demi-largeur c·T/2 en CW,
    c/2B en LFM) ;
  * bruit : maximum de k échantillons de bruit complexe par case (k = durée
    de la case × fréquence d'échantillonnage) ;
  * normalisation par le niveau MOYEN du bruit dans une case (connu) -> RSB en dB.
    (Pas de normalisation par cellules voisines : pas de bandes sombres autour
    des échos forts, et pas de dépendance au contenu de la vignette.)

Vignette : 32 faisceaux de 1° × 64 cases de 4 m (= 32° × 256 m), centrée sur un candidat.
"""
from __future__ import annotations

import numpy as np

C = 1500.0
PB, PR = 32, 64              # vignette : faisceaux × cases distance
P_DBRG, P_DR = 1.0, 4.0      # pas : 1° et 4 m
DB_LO, DB_HI = -5.0, 50.0    # dynamique stockée (dB au-dessus du bruit moyen)

# Types d'impulsion du jeu de données : (nom, Tp s, B Hz, sonar)
PULSES = {   # f0 : fréquence centrale (Hz) ; z_sonar : immersion de l'antenne (m), None = tirée au hasard
    0: dict(nom="coque CW 100 ms", Tp=0.1, B=10.0, pulse="CW", f0=7000.0, z_sonar=7.0),
    1: dict(nom="coque LFM 200 ms · 1 kHz", Tp=0.2, B=1000.0, pulse="LFM", f0=7000.0, z_sonar=7.0),
    2: dict(nom="remorqué LFM 1 s · 500 Hz", Tp=1.0, B=500.0, pulse="LFM", f0=1500.0, z_sonar=None),
}


def half_width(pulse, Tp, B):
    return C * Tp / 2.0 if pulse == "CW" else C / (2.0 * B)


def fs_of(pulse, Tp, B):
    beff = B if pulse == "LFM" else 1.0 / Tp
    return max(4.0 * beff, 2000.0)


def _beam_amp(beams_deg, brg, bw_h):
    d = (beams_deg[:, None] - np.asarray(brg)[None, :] + 180.0) % 360.0 - 180.0
    gain_db = np.maximum(-3.0 * (d / (bw_h / 2.0)) ** 2, -30.0)
    return 10 ** (2 * gain_db / 20.0)                          # [n_beams, n_pts]


def _range_amp(r_edges, r_pts, hw):
    lo, hi = r_edges[:-1, None], r_edges[1:, None]
    r = np.asarray(r_pts)[None, :]
    d = np.where(r < lo, lo - r, np.where(r > hi, r - hi, 0.0))
    return np.clip(1.0 - d / max(hw, 1e-3), 0.0, 1.0)          # [n_cells, n_pts]


def render(points, beams_deg, r_edges, hw, bw_h, fs, rng, sigma2=1.0):
    """RSB en dB [n_beams, n_cells] d'un ensemble de points (brg, r, P) + bruit."""
    nb, nr = len(beams_deg), len(r_edges) - 1
    S = np.zeros((nb, nr), dtype=complex)
    if points:
        pts = np.asarray(points, dtype=float)
        amp = np.sqrt(pts[:, 2]) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(pts)))
        S = (_beam_amp(beams_deg, pts[:, 0], bw_h) * amp[None, :]) @ _range_amp(r_edges, pts[:, 1], hw).T
    dt = 2.0 * (r_edges[1] - r_edges[0]) / C
    k = max(1, int(round(dt * fs)))
    u = rng.random((nb, nr))
    noise_max = -np.log1p(-u ** (1.0 / k)) * sigma2
    nz = np.sqrt(sigma2 / 2) * (rng.standard_normal((nb, nr)) + 1j * rng.standard_normal((nb, nr)))
    P = np.maximum(np.abs(S + nz) ** 2, noise_max)
    mean_noise = sigma2 * np.sum(1.0 / np.arange(1, k + 1))    # E[max de k exponentielles]
    return 10 * np.log10(P / mean_noise)


def patch_grid(brg_c, r_c):
    beams = brg_c + (np.arange(PB) - PB / 2 + 0.5) * P_DBRG
    r_edges = r_c + (np.arange(PR + 1) - PR / 2) * P_DR
    return beams, r_edges


def to_unit(db):
    return np.clip((db - DB_LO) / (DB_HI - DB_LO), 0, 1).astype(np.float16)


def from_unit(x):
    return np.asarray(x, dtype=float) * (DB_HI - DB_LO) + DB_LO
