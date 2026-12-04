"""
Modèles d'objets réflecteurs, COMMUNS au jeu de données et à l'interface (v2).

Chaque objet = liste de points brillants (dr, dx, w) :
  dr : décalage en distance (m, le long du faisceau)
  dx : décalage transverse (m, converti en relèvement à la distance r)
  w  : fraction de la puissance totale de l'objet

Règles anti-raccourci (le réseau ne doit pas apprendre un artefact du simulateur) :
  * tous les objets reçoivent le MÊME modèle de trajets multiples ;
  * le niveau total de chaque objet est tiré dans la MÊME plage, quelle que soit la classe.
Ce qui reste pour distinguer les classes : la FORME de l'écho.

  sous-marin : coque de 70-120 m ; points forts à l'avant, au kiosque, à l'arrière,
               plus la coque (renforcée par le travers, reflet spéculaire)
  épave      : 15-90 m, 2-6 points irréguliers
  banc       : nuage de 20-60 diffuseurs, 40-300 m, très fluctuant
"""
from __future__ import annotations

import numpy as np

CLASSES = ["bruit", "sous-marin", "épave", "banc"]
NOISE, SUB, WRECK, SCHOOL = 0, 1, 2, 3


def _rotate(s, aspect_deg):
    a = np.radians(aspect_deg)
    return s * np.cos(a), s * np.sin(a)          # (dr, dx)


def submarine(rng, length=None, aspect=None):
    L = length if length is not None else rng.uniform(70.0, 120.0)
    a = aspect if aspect is not None else rng.uniform(0.0, 180.0)
    s = np.array([0.5, 0.22, -0.5]) * L           # avant, kiosque, arrière
    w = np.array([0.22, 0.30, 0.13])
    hull_s = np.linspace(-0.45, 0.45, 12) * L     # coque continue
    broadside = abs(np.sin(np.radians(a))) ** 6   # reflet spéculaire par le travers
    hull_w = np.full(12, (0.35 + 0.6 * broadside) / 12)
    s = np.r_[s, hull_s]
    w = np.r_[w, hull_w]
    dr, dx = _rotate(s, a)
    return list(zip(dr, dx, w / w.sum())), dict(length=L, aspect=a)


def wreck(rng):
    L = rng.uniform(15.0, 90.0)
    n = int(rng.integers(2, 7))
    a = rng.uniform(0.0, 180.0)
    s = rng.uniform(-0.5, 0.5, n) * L
    w = rng.dirichlet(np.ones(n) * 0.7)
    dr, dx = _rotate(s, a)
    return list(zip(dr, dx, w)), dict(length=L, aspect=a)


def school(rng):
    n = int(rng.integers(20, 61))
    sr, sx = rng.uniform(40.0, 300.0), rng.uniform(40.0, 300.0)
    dr = rng.normal(0, sr / 4, n)
    dx = rng.normal(0, sx / 4, n)
    w = rng.exponential(1.0, n)
    return list(zip(dr, dx, w / w.sum())), dict(length=max(sr, sx), aspect=0.0)


MAKERS = {SUB: submarine, WRECK: wreck, SCHOOL: school}


def with_multipath(points, rng):
    """Même modèle de trajets multiples pour tous : 0-3 copies retardées de 5-150 m, -2 à -12 dB."""
    out = list(points)
    for _ in range(int(rng.integers(0, 4))):
        delay = rng.uniform(5.0, 150.0)
        g = 10 ** (rng.uniform(-12.0, -2.0) / 10.0)
        out += [(dr + delay, dx, w * g) for dr, dx, w in points]
    return out


def make(kind, rng):
    pts, info = MAKERS[kind](rng)
    return with_multipath(pts, rng), info


def to_absolute(points, brg0_deg, r0_m, power_total):
    """Points relatifs -> (relèvement °, distance m, puissance) autour de (brg0, r0)."""
    return [(brg0_deg + np.degrees(dx / max(r0_m, 1.0)), r0_m + dr, power_total * w) for dr, dx, w in points]
