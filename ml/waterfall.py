"""
Écran « waterfall » (cascade) : on empile les pings successifs, le plus récent en haut.

Un opérateur ne juge pas sur un seul ping : il regarde comment chaque écho évolue d'un ping à l'autre.
  - un sous-marin BOUGE : sa trace est oblique (son relèvement et/ou sa distance changent régulièrement) ;
  - une épave est IMMOBILE : trace verticale, toujours au même endroit ;
  - un banc de poissons DÉRIVE lentement et SCINTILLE : trace hachée, d'intensité très variable ;
  - le bruit ne laisse pas de trace : il change à chaque ping.

Même scène que l'IA (ml/infer2.build_scene : sous-marin avec ses trajets multiples, épaves, bancs),
re-rendue à chaque ping après avoir déplacé les objets. Hypothèses : frégate immobile, index de cible
du sous-marin constant (on ne recalcule pas la propagation à chaque ping), pas d'effet Doppler.

Deux vues :
  - relèvement-temps : pour chaque faisceau, l'écho le plus fort sur toute la distance ;
  - distance-temps : dans un secteur de ±10° autour du sous-marin, l'écho le plus fort par case de distance.
"""
from __future__ import annotations

import numpy as np

from .infer2 import C, N_B, N_R, build_scene
from .objects import SCHOOL, SUB, WRECK

from .patches import render

KNOT = 0.5144


def _move(pts, dx, dy, gain):
    """Déplace des points (relèvement °, distance m, puissance, ...) de (dx est, dy nord) mètres."""
    out = []
    for p in pts:
        b, r = np.radians(p[0]), p[1]
        x, y = r * np.sin(b) + dx, r * np.cos(b) + dy
        out.append((np.degrees(np.arctan2(x, y)) % 360.0, float(np.hypot(x, y)), p[2] * gain))
    return out


def wrap180(b):
    return (np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


def waterfall(res, speed_kn=6.0, n_pings=40, decoys=True, seed=0, sector_deg=10.0):
    """Les n_pings derniers pings ; la ligne du haut (t = 0) est le ping lancé dans l'appli.

    Même scène que l'onglet IA (build_scene avec la même graine) : la ligne t = 0 est exactement
    l'écran de l'étage 1 de l'IA, réduit au maximum sur la distance (ou sur le secteur)."""
    objects, sig, rng = build_scene(res, decoys=decoys, seed=seed)
    R = sig["R"]
    pri = 2.0 * R / C + 1.0                                   # on attend le retour de la portée maximale
    times = (np.arange(n_pings) - (n_pings - 1)) * pri        # … , -2 PRI, -PRI, 0 (ping actuel)
    beams = (np.arange(N_B) + 0.5) * 360.0 / N_B
    r_edges = np.linspace(0.0, R, N_R + 1)
    rc = 0.5 * (r_edges[1:] + r_edges[:-1])
    blind = max(2, int(300.0 / (r_edges[1] - r_edges[0])))   # zone aveugle (émission), comme l'écran IA

    # ping actuel : rendu en premier, avec le même tirage aléatoire que l'étage 1 de l'IA
    now = render([q for o in objects for q in o["pts"]], beams, r_edges, sig["hw"], sig["bw_h"], sig["fs"], rng)

    hdg = np.radians(float(res["stamp"]["sub"].get("heading", 0.0)))
    v_sub = speed_kn * KNOT
    for o in objects:
        if o["kind"] == SUB:
            o["vel"] = (v_sub * np.sin(hdg), v_sub * np.cos(hdg))
        elif o["kind"] == SCHOOL:
            a = rng.uniform(0, 2 * np.pi)
            o["vel"] = (0.5 * np.sin(a), 0.5 * np.cos(a))      # dérive lente, ≈ 1 nœud
        else:
            o["vel"] = (0.0, 0.0)

    sub = next((o for o in objects if o["kind"] == SUB), None)
    brg0 = sub["brg"] if sub is not None else float(res["geo"]["bearing"])
    if sub is not None:
        # secteur distance-temps centré sur la trajectoire du sous-marin et assez large pour la contenir
        (b_beg, _, _), = _move([(sub["brg"], sub["r"], 1.0)], sub["vel"][0] * times[0], sub["vel"][1] * times[0], 1.0)
        span = (brg0 - b_beg + 180.0) % 360.0 - 180.0
        brg0 = (b_beg + span / 2.0) % 360.0
        sector_deg = max(sector_deg, abs(span) / 2.0 + 5.0)
    d = (beams - brg0 + 180.0) % 360.0 - 180.0
    sec = np.abs(d) <= sector_deg

    bt = np.zeros((n_pings, N_B))
    rt = np.zeros((n_pings, N_R))
    tracks = {i: [] for i in range(len(objects))}
    for k, t in enumerate(times):
        if k == n_pings - 1:
            db = now.copy()
        else:
            pts = []
            for o in objects:
                if o["kind"] == WRECK:
                    g = 10 ** (rng.normal(0, 1.0) / 10)       # écho stable
                elif o["kind"] == SCHOOL:
                    g = 0.0 if rng.random() < 0.25 else 10 ** (rng.normal(0, 4.0) / 10)   # scintille, disparaît
                else:
                    g = 1.0
                pts += _move(o["pts"], o["vel"][0] * t, o["vel"][1] * t, g)
            db = render(pts, beams, r_edges, sig["hw"], sig["bw_h"], sig["fs"], rng)
        for i, o in enumerate(objects):
            (b, r, _), = _move([(o["brg"], o["r"], 1.0)], o["vel"][0] * t, o["vel"][1] * t, 1.0)
            tracks[i].append((b, r))
        db[:, :blind] = -10.0
        bt[k] = db.max(axis=1)
        rt[k] = db[sec].max(axis=0)
    order = np.argsort(wrap180(beams))                       # nord au centre : -180° … +180°
    beams, bt = wrap180(beams)[order], bt[:, order]
    brg0 = float(wrap180(brg0))
    truth = [dict(kind=o["kind"], brg=list(wrap180([p[0] for p in tracks[i]])), r=[p[1] for p in tracks[i]])
             for i, o in enumerate(objects)]
    return dict(t=times, beams=beams, r=rc, bt=bt, rt=rt, truth=truth, pri=pri, speed_kn=speed_kn,
                brg0=brg0, sector=sector_deg, heading=float(np.degrees(hdg)), R=R)
