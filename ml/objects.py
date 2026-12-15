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


DIRECT, VIA_SURFACE, VIA_BOTTOM = 0, 1, 2


def with_multipath(points, rng):
    """Même modèle de trajets multiples pour tous : 0-3 copies retardées de 5-150 m, -2 à -12 dB.

    Chaque point reçoit un 4e champ : le trajet de retour (DIRECT, VIA_SURFACE ou VIA_BOTTOM), qui fixe
    l'angle vertical d'arrivée sur le sonar (utile à l'interférométrie)."""
    out = [(dr, dx, w, DIRECT) for dr, dx, w in points]
    for _ in range(int(rng.integers(0, 4))):
        delay = rng.uniform(5.0, 150.0)
        g = 10 ** (rng.uniform(-12.0, -2.0) / 10.0)
        path = int(rng.choice([VIA_SURFACE, VIA_BOTTOM]))
        out += [(dr + delay, dx, w * g, path) for dr, dx, w in points]
    return out


def make(kind, rng):
    pts, info = MAKERS[kind](rng)
    return with_multipath(pts, rng), info


def add_lloyd(points, z_obj, z_sonar, r, rng, p=0.85):
    """Reflet en surface qui arrive EN MÊME TEMPS que l'écho direct (miroir de Lloyd).

    Le trajet par la surface n'est plus long que de ≈ 2·z_sonar·z_obj / r : à quelques km, moins d'un mètre.
    L'écho direct et son reflet se superposent donc ; seul leur angle d'arrivée diffère (par en dessous /
    par au-dessus). Perte à la réflexion : 1 à 10 dB."""
    if rng.random() > p:
        return list(points)
    g = 10 ** (-rng.uniform(1.0, 10.0) / 10.0)
    dr = z_sonar * z_obj / max(r, 1.0)
    return list(points) + [(q[0] + dr, q[1], q[2] * g, VIA_SURFACE) for q in points if (len(q) < 4 or q[3] == DIRECT)]


def elevation(path, z_obj, z_sonar, z_bottom, r):
    """Angle vertical d'arrivée (rad, positif vers le bas) par la méthode des images, fond plat, sans réfraction.

    direct : la cible elle-même ; via surface : son image au-dessus de la surface (-z) ;
    via fond : son image sous le fond (2·fond - z)."""
    z_img = {DIRECT: z_obj, VIA_SURFACE: -z_obj, VIA_BOTTOM: 2 * z_bottom - z_obj}[path]
    return float(np.arctan2(z_img - z_sonar, r))


def to_absolute(points, brg0_deg, r0_m, power_total, elev=None):
    """Points relatifs -> (relèvement °, distance m, puissance, angle vertical rad) autour de (brg0, r0).

    elev : fonction trajet -> angle vertical (ou nombre) ; None = 0."""
    out = []
    for p in points:
        dr, dx, w = p[:3]
        path = p[3] if len(p) > 3 else DIRECT
        e = 0.0 if elev is None else (elev(path) if callable(elev) else float(elev))
        out.append((brg0_deg + np.degrees(dx / max(r0_m, 1.0)), r0_m + dr, power_total * w, e))
    return out
