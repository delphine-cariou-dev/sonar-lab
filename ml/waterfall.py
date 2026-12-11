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

CARGO = 9   # source de bruit propre au mode passif (pas une classe de l'IA)
from .patches import render
from .synth import Scene

KNOT = 0.5144


def _move(pts, dx, dy, gain):
    """Déplace des points (relèvement °, distance m, puissance, ...) de (dx est, dy nord) mètres."""
    out = []
    for p in pts:
        b, r = np.radians(p[0]), p[1]
        x, y = r * np.sin(b) + dx, r * np.cos(b) + dy
        out.append((np.degrees(np.arctan2(x, y)) % 360.0, float(np.hypot(x, y)), p[2] * gain))
    return out


def waterfall(res, n_pings=40, speed_kn=6.0, decoys=True, seed=0, sector_deg=10.0):
    objects, sig, rng = build_scene(res, decoys=decoys, seed=seed)
    R = sig["R"]
    pri = 2.0 * R / C + 1.0                                   # on attend le retour de la portée maximale
    times = np.arange(n_pings) * pri
    beams = (np.arange(N_B) + 0.5) * 360.0 / N_B
    r_edges = np.linspace(0.0, R, N_R + 1)
    rc = 0.5 * (r_edges[1:] + r_edges[:-1])
    blind = max(2, int(300.0 / (r_edges[1] - r_edges[0])))   # zone aveugle (émission), comme l'écran IA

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
        (b_end, _, _), = _move([(sub["brg"], sub["r"], 1.0)], sub["vel"][0] * times[-1], sub["vel"][1] * times[-1], 1.0)
        span = (b_end - brg0 + 180.0) % 360.0 - 180.0
        brg0 = (brg0 + span / 2.0) % 360.0
        sector_deg = max(sector_deg, abs(span) / 2.0 + 5.0)
    d = (beams - brg0 + 180.0) % 360.0 - 180.0
    sec = np.abs(d) <= sector_deg

    bt = np.zeros((n_pings, N_B))
    rt = np.zeros((n_pings, N_R))
    tracks = {i: [] for i in range(len(objects))}
    for k, t in enumerate(times):
        pts = []
        for i, o in enumerate(objects):
            if o["kind"] == WRECK:
                g = 10 ** (rng.normal(0, 1.0) / 10)           # écho stable
            elif o["kind"] == SCHOOL:
                g = 0.0 if rng.random() < 0.25 else 10 ** (rng.normal(0, 4.0) / 10)   # scintille, disparaît
            else:
                g = 1.0
            dx, dy = o["vel"][0] * t, o["vel"][1] * t
            pts += _move(o["pts"], dx, dy, g)
            (b, r, _), = _move([(o["brg"], o["r"], 1.0)], dx, dy, 1.0)
            tracks[i].append((b, r))
        db = render(pts, beams, r_edges, sig["hw"], sig["bw_h"], sig["fs"], rng)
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


# ---------------------------------------------------------------------------------------------
# Waterfall PASSIF : on n'émet rien, on écoute le bruit rayonné par les navires (BTR, bearing-time record)
# ---------------------------------------------------------------------------------------------
F_PASSIVE = 500.0      # Hz, centre de la bande d'écoute
B_PASSIVE = 500.0      # Hz, largeur de bande (250–750 Hz)
T_INT = 2.0            # s, temps d'intégration d'une ligne
SL_CARGO = 175.0       # dB re 1 µPa @ 1 m dans la bande : ordre de grandeur pour un cargo (hypothèse)


def wrap180(b):
    return (np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


def _beam_gain(beams, brg, bw_h, floor_db=-40.0):
    d = wrap180(beams[:, None] - np.asarray(brg)[None, :])
    return 10 ** (np.maximum(-3.0 * (d / (bw_h / 2.0)) ** 2, floor_db) / 10.0)


def _pos(brg, r):
    b = np.radians(brg)
    return r * np.sin(b), r * np.cos(b)


def passive_waterfall(res, n_lines=120, dt=10.0, speed_kn=6.0, sl_sub=145.0, seed=0, n_beams=180):
    """Énergie reçue par faisceau, ligne après ligne. Sortie normalisée : indice de détection
    d = RSB·√(B·T) + bruit N(0,1)  (détecteur d'énergie)."""
    from sonar_tp.physics import directivity_index, wenz_noise_db
    rng = np.random.default_rng(seed)
    scene = Scene(res, None, rng)
    p = res["params"]
    bw_h, bw_v = float(p["bw_h"]), float(p["bw_v"])
    wind = float(res["budget"]["wind"])
    NL = float(wenz_noise_db(F_PASSIVE, wind)[0])
    DI = float(directivity_index(bw_h, bw_v))
    NLB = NL + 10 * np.log10(B_PASSIVE) - DI                       # bruit dans un faisceau, dans la bande
    sqrt_bt = np.sqrt(B_PASSIVE * T_INT)
    times = np.arange(n_lines) * dt
    beams = -180.0 + (np.arange(n_beams) + 0.5) * 360.0 / n_beams

    def tl_at(r, z):
        j = int(np.clip(np.searchsorted(scene.r, r), 0, len(scene.r) - 1))
        i = int(np.clip(np.searchsorted(scene.z, z), 0, len(scene.z) - 1))
        if r > scene.r[-1]:                                          # au-delà de la grille : divergence sphérique
            return float(scene.tl[i, -1] + 20 * np.log10(r / scene.r[-1]))
        return float(scene.tl[i, j])

    hdg = np.radians(float(res["stamp"]["sub"].get("heading", 0.0)))
    v = speed_kn * KNOT
    x0, y0 = _pos(res["geo"]["bearing"], res["geo"]["dist"])
    sources = [dict(kind=SUB, name="sous-marin", x=x0, y=y0, vx=v * np.sin(hdg), vy=v * np.cos(hdg),
                    z=float(res["stamp"]["sub"]["depth"]), SL=sl_sub)]
    for k in range(2):                                               # trafic marchand : bruyant, en surface
        x, y = _pos(rng.uniform(0, 360), rng.uniform(6000, 25000))
        c, vs = rng.uniform(0, 2 * np.pi), rng.uniform(10, 16) * KNOT
        sources.append(dict(kind=CARGO, name="cargo", x=x, y=y, vx=vs * np.sin(c), vy=vs * np.cos(c), z=5.0,
                            SL=SL_CARGO + rng.uniform(-5, 5)))

    img = np.zeros((n_lines, n_beams))
    truth = []
    for s in sources:
        s["brg"], s["r"], s["snr_db"] = [], [], []
    for k, t in enumerate(times):
        snr = np.zeros(n_beams)
        for s in sources:
            x, y = s["x"] + s["vx"] * t, s["y"] + s["vy"] * t
            r, b = float(np.hypot(x, y)), float(np.degrees(np.arctan2(x, y)))
            snr_db = s["SL"] + rng.normal(0, 1.0) - tl_at(r, s["z"]) - NLB
            s["brg"].append(float(wrap180(b))); s["r"].append(r); s["snr_db"].append(snr_db)
            snr += _beam_gain(beams, [b], bw_h)[:, 0] * 10 ** (snr_db / 10)
        img[k] = snr * sqrt_bt + (1.0 + snr) * rng.standard_normal(n_beams)
    for s in sources:
        truth.append(dict(kind=s["kind"], name=s["name"], brg=s["brg"], r=s["r"], snr_db=s["snr_db"], SL=s["SL"]))
    return dict(t=times, beams=beams, img=img, truth=truth, NL=NL, DI=DI, NLB=NLB, B=B_PASSIVE, T=T_INT,
                f=F_PASSIVE, sqrt_bt=sqrt_bt, dt=dt, speed_kn=speed_kn, heading=float(np.degrees(hdg)),
                sl_sub=sl_sub, bw_h=bw_h)
