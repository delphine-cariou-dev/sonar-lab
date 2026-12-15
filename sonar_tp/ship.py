"""
Frégate porteuse du sonar de coque : dimensions génériques et silhouette.

Ordre de grandeur d'une frégate de lutte anti-sous-marine (~140 m).
Le sonar de coque est logé dans un dôme sous l'étrave.
Valeurs génériques, à but pédagogique.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrigateSpec:
    nom: str = "Frégate ASM"
    longueur: float = 140.0          # m
    largeur: float = 20.0            # m
    tirant_eau: float = 5.5          # m (quille)
    franc_bord: float = 7.0          # m (pont au-dessus de l'eau)
    dome_pos: float = 0.10           # position du dôme depuis l'étrave (fraction de L)
    dome_long: float = 9.0           # m
    immersion_sonar: float = 7.0     # m, centre acoustique de l'antenne
    fond_mini: float = 15.0          # m, profondeur minimale pour naviguer


FRIGATE = FrigateSpec()


def silhouette(x_center, cap_sens=1, spec: FrigateSpec = FRIGATE):
    """Polygones de la frégate en vue de côté (x, z), z positif vers le bas.

    cap_sens = +1 : étrave vers les x croissants.
    """
    L, T, F = spec.longueur, spec.tirant_eau, spec.franc_bord

    def X(xl):  # xl : 0 = étrave, L = poupe
        return x_center + cap_sens * (L / 2 - np.asarray(xl, dtype=float))

    # Coque : étrave lancée, tableau arrière
    hull_xl = [0.0, 6.0, 0.10 * L, 0.85 * L, L, L, 0.04 * L, -3.0]
    hull_z = [-F - 1.0, 0.5 * T, T, T, 0.6 * T, -F + 0.5, -F, -F - 1.0]
    # Superstructure : bloc passerelle + hangar
    sup_xl = [0.25 * L, 0.27 * L, 0.42 * L, 0.45 * L, 0.80 * L, 0.80 * L, 0.25 * L]
    sup_z = [-F, -F - 9.0, -F - 9.0, -F - 6.0, -F - 6.0, -F, -F]
    # Mât
    mast_xl = [0.33 * L, 0.335 * L, 0.355 * L, 0.36 * L]
    mast_z = [-F - 9.0, -F - 24.0, -F - 24.0, -F - 9.0]
    # Dôme sonar sous l'étrave
    a = spec.dome_long / 2
    c0 = spec.dome_pos * L + a
    t = np.linspace(0, np.pi, 30)
    dome_xl = c0 + a * np.cos(t)
    dome_z = T * 0.7 + (spec.immersion_sonar + 1.5 - T * 0.7) * np.sin(t)
    return dict(
        hull=(X(hull_xl), np.array(hull_z)),
        superstructure=(X(sup_xl), np.array(sup_z)),
        mast=(X(mast_xl), np.array(mast_z)),
        dome=(X(dome_xl), dome_z),
        sonar=(float(X(c0)), spec.immersion_sonar),
    )


# ---------------------------------------------------------------------------
# Géométrie sur la carte
# ---------------------------------------------------------------------------
M_PER_DEG = 111_195.0


def offset(lat, lon, dist_m, bearing_deg):
    """Point situé à dist_m dans la direction bearing_deg (approximation plane)."""
    b = np.radians(bearing_deg)
    lat2 = lat + dist_m * np.cos(b) / M_PER_DEG
    lon2 = lon + dist_m * np.sin(b) / (M_PER_DEG * np.cos(np.radians(lat)))
    return float(lat2), float(lon2)


def range_bearing(lat1, lon1, lat2, lon2):
    """Distance (m) et relèvement vrai (°) de 1 vers 2 (approximation plane)."""
    dy = (lat2 - lat1) * M_PER_DEG
    dx = (lon2 - lon1) * M_PER_DEG * np.cos(np.radians(0.5 * (lat1 + lat2)))
    return float(np.hypot(dx, dy)), float(np.degrees(np.arctan2(dx, dy)) % 360)


def aspect_angle(sub_heading, bearing_sub_to_ship):
    """Angle d'aspect du sous-marin vu par la frégate (0° = vu de l'avant, 90° = travers)."""
    a = (bearing_sub_to_ship - sub_heading + 180) % 360 - 180
    return float(abs(a))
