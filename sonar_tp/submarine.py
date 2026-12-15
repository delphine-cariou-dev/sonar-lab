"""
Sous-marin « standard » : dimensions et silhouette (vue de côté).

Ordre de grandeur d'un sous-marin nucléaire d'attaque moderne
(~100 m de long, ~9 m de diamètre). Valeurs génériques, à but pédagogique.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SubmarineSpec:
    nom: str = "Sous-marin standard"
    longueur: float = 100.0      # m
    diametre: float = 9.0        # m
    kiosque_long: float = 14.0   # m
    kiosque_haut: float = 6.5    # m au-dessus de la coque
    kiosque_pos: float = 0.28    # position du kiosque depuis l'avant (fraction de L)
    immersion_periscopique: float = 18.0   # m (axe)
    marge_fond: float = 10.0     # m, garde minimale sous la quille


SUB = SubmarineSpec()


def hull_radius(x, spec: SubmarineSpec = SUB):
    """Rayon de la coque en fonction de x (0 = avant, L = arrière)."""
    L, R = spec.longueur, spec.diametre / 2
    x = np.asarray(x, dtype=float)
    lb, ls = 0.12 * L, 0.32 * L
    r = np.full_like(x, R)
    bow = x < lb
    r[bow] = R * np.sqrt(np.clip(1 - ((lb - x[bow]) / lb) ** 2, 0, 1))
    stern = x > L - ls
    u = (x[stern] - (L - ls)) / ls
    r[stern] = R * (1 - u**1.8) + 0.06 * R * u
    return r


def silhouette(x_center, z_axis, cap_sens=1, spec: SubmarineSpec = SUB):
    """Polygones (coque, kiosque, safran) en coordonnées (x, z), z positif vers le bas.

    cap_sens = +1 : avant vers les x croissants ; -1 : vers les x décroissants.
    """
    L = spec.longueur
    xs = np.linspace(0, L, 160)
    r = hull_radius(xs, spec)
    # x local -> x global (avant du côté cap_sens)
    xg = x_center + cap_sens * (L / 2 - xs)
    hull_x = np.concatenate([xg, xg[::-1]])
    hull_z = np.concatenate([z_axis - r, (z_axis + r)[::-1]])

    R = spec.diametre / 2
    k0 = spec.kiosque_pos * L
    k1 = k0 + spec.kiosque_long
    kx_local = np.array([k0, k0 + 0.15 * spec.kiosque_long, k1 - 0.1 * spec.kiosque_long, k1])
    kz = np.array([z_axis - R + 0.3, z_axis - R - spec.kiosque_haut,
                   z_axis - R - spec.kiosque_haut, z_axis - R + 0.3])
    sail_x = x_center + cap_sens * (L / 2 - kx_local)

    # Safran vertical à l'arrière
    rx_local = np.array([L - 6.0, L - 1.5, L - 0.5, L - 6.0])
    rz = np.array([z_axis - 0.6, z_axis - R - 1.8, z_axis - R - 1.8, z_axis - 0.6])
    rud_x = x_center + cap_sens * (L / 2 - rx_local)
    rud2_z = 2 * z_axis - rz  # safran inférieur (symétrique)

    return dict(hull=(hull_x, hull_z), sail=(sail_x, kz),
                rudder=(rud_x, rz), rudder_low=(rud_x, rud2_z))
