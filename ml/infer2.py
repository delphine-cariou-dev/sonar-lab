"""
Inférence v2 sur le ping courant : chaîne à DEUX ÉTAGES, comme un vrai sonar.

  Étage 1 — détection (CFAR) : sur l'écran complet (128 faisceaux × 128 cases de
    62,5 m, 0-8 km), on garde les maxima locaux au-dessus d'un seuil réglé pour
    une probabilité de fausse alarme de 1e-5 par case (environ 0,2 fausse alarme par écran),
    avec suppression des non-maxima (un seul candidat par objet), 6 au plus.
    Question posée : « y a-t-il un écho ici ? »
  Étage 2 — classification (CNN) : pour chaque candidat, vignette haute résolution
    (32 faisceaux de 1° × 64 cases de 4 m) -> bruit / sous-marin / épave / banc.
    Question posée : « quel objet a produit cet écho ? »

Les objets sont placés aux niveaux PHYSIQUES du ping : le sous-marin avec ses vrais
trajets (une copie de la coque par arrivée), les leurres avec la perte de propagation
de la grille au point où on les pose. Le jeu d'entraînement couvre 14-55 dB : un
objet plus fort est ramené à 55 dB et signalé.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .objects import CLASSES, NOISE, SCHOOL, SUB, WRECK, make, submarine, to_absolute
from .patches import P_DBRG, P_DR, patch_grid, render
from .synth import Scene

ROOT = Path(__file__).resolve().parents[1]
C = 1500.0
N_B, N_R = 128, 128
R_MIN_SCREEN = 8000.0      # portée minimale de l'écran ; étendue pour inclure le sous-marin
PFA_CELL = 1e-5            # Pfa par case de l'écran grossier (16 384 cases -> ~0,2 fausse alarme par écran)
MAX_CAND = 6
SNR_CAP = 55.0              # haut de la plage d'entraînement
ASSOC_M, ASSOC_DEG = 200.0, 6.0
SAS_HALF = 150.0           # demi-largeur de la vue SAS de dessus (m) : 300 m × 300 m


def find_checkpoint():
    """Dernier modèle de vignettes entraîné : data/ml2*/runs/*/best.pth, ou None."""
    c = sorted((ROOT / "data").glob("ml2*/runs/*/best.pth"), key=lambda p: p.stat().st_mtime)
    return c[-1] if c else None


def sub_threshold(ckpt):
    """Seuil sur P(sous-marin) à Pfa 5 % lu dans eval_vignettes_*.json, sinon None (classe la plus probable)."""
    for e in sorted(Path(ckpt).parent.glob("eval_vignettes_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        d = json.loads(e.read_text(encoding="utf-8"))["detecteurs"].get("CNN", {})
        if "seuil_a_pfa_0.05" in d:
            return float(d["seuil_a_pfa_0.05"]), e.name
    return None, None


@lru_cache(maxsize=2)
def _load(ckpt_str, mtime):
    import torch
    from .model_patch import PatchCNN
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st = torch.load(ckpt_str, map_location=device)
    m = PatchCNN().to(device)
    m.load_state_dict(st["state_dict"])
    m.eval()
    return m, device, float(st.get("val_auc", np.nan))


def _cap(pts):
    """RSB total d'un objet (dB) ; ramené à SNR_CAP s'il dépasse. Puissances déjà en unités de bruit."""
    tot = sum(p[2] for p in pts)
    snr = 10 * np.log10(max(tot, 1e-30))
    if snr <= SNR_CAP:
        return pts, snr, False
    f = 10 ** ((SNR_CAP - snr) / 10.0)
    return [(b, r, P * f) for b, r, P in pts], snr, True


def build_scene(res, decoys=True, seed=0):
    """Objets du ping (positions absolues, puissances / bruit) + vérité terrain."""
    rng = np.random.default_rng(seed)
    scene = Scene(res, None, rng)
    noise = scene.noise_mf
    objects = []
    r_sub = C * max(res["arrivals"], key=lambda a: a["level"])["t"] / 2.0 if res["arrivals"] else res["geo"]["dist"]
    R = float(np.clip(r_sub + 2000.0, R_MIN_SCREEN, 25000.0))
    # sous-marin : forme commune (ml/objects.py), une copie par trajet réel du ping
    if res["arrivals"]:
        shape, info = submarine(rng, length=100.0, aspect=res["geo"]["aspect"])
        pts = []
        for a in res["arrivals"]:
            pts += to_absolute(shape, scene.brg_sub, C * a["t"] / 2.0, 10 ** (a["level"] / 10.0) / noise)
        a0 = max(res["arrivals"], key=lambda a: a["level"])
        objects.append(dict(kind=SUB, brg=scene.brg_sub % 360, r=C * a0["t"] / 2.0, pts=pts,
                            rs=[C * a["t"] / 2.0 for a in res["arrivals"]]))   # un écho par trajet
    if decoys:
        for kind, n in ((WRECK, rng.integers(1, 3)), (SCHOOL, rng.integers(1, 3))):
            for _ in range(int(n)):
                brg, r = rng.uniform(0, 360), rng.uniform(900, min(R, 9000.0) - 400)
                z = scene.bottom_at(r) - 3.0 if kind == WRECK else rng.uniform(15, max(20, min(200, scene.bottom_at(r) - 10)))
                ts = rng.uniform(5, 20) if kind == WRECK else rng.uniform(-10, 12)
                r_app, P = scene.echo_at(r, z, ts)
                rel, _ = make(kind, rng)
                objects.append(dict(kind=kind, brg=brg, r=r_app, pts=to_absolute(rel, brg, r_app, P / noise)))
    for o in objects:
        o["pts"], o["snr"], o["capped"] = _cap(o["pts"])
    p = res["params"]
    sig = dict(R=R, hw=scene.half_width, fs=scene.fs, bw_h=scene.bw_h, pulse=p["pulse"], Tp=p["Tp"], B=p["B"],
               noise_added=scene.noise_added)
    return objects, sig, rng


def stage1(objects, sig, rng):
    """Écran complet grossier + candidats (maxima locaux au-dessus du seuil CFAR, suppression des non-maxima)."""
    beams = (np.arange(N_B) + 0.5) * 360.0 / N_B
    r_edges = np.linspace(0.0, sig["R"], N_R + 1)
    pts = [q for o in objects for q in o["pts"]]
    db = render(pts, beams, r_edges, sig["hw"], sig["bw_h"], sig["fs"], rng)
    # Seuil CFAR. Chaque case grossière contient k échantillons de bruit (sortie du filtre adapté) :
    # on y garde le plus fort. P(max des k > T·σ²) = 1 - (1 - e^-T)^k ≈ k·e^-T  =>  T = ln(k / Pfa).
    # L'écran est affiché en dB au-dessus du niveau MOYEN de ce maximum (σ²·H_k) : on convertit.
    k = max(1, int(round(2.0 * (r_edges[1] - r_edges[0]) / C * sig["fs"])))
    det_db = 10 * np.log10(np.log(k / PFA_CELL) / np.sum(1.0 / np.arange(1, k + 1)))
    d = db.copy()
    d[:, :max(2, int(300.0 / (r_edges[1] - r_edges[0])))] = -99    # zone aveugle (émission)
    cands = []
    nb = 4                                          # voisinage supprimé : ±11° et ±320 m
    nr = max(2, int(round(320.0 / (r_edges[1] - r_edges[0]))))
    while len(cands) < MAX_CAND:
        k = int(np.argmax(d))
        ib, ir = divmod(k, N_R)
        if d[ib, ir] < det_db:
            break
        cands.append(dict(brg=float(beams[ib]), r=float((r_edges[ir] + r_edges[ir + 1]) / 2), db=float(d[ib, ir])))
        rows = [(ib + j) % N_B for j in range(-nb, nb + 1)]
        d[np.ix_(rows, np.arange(max(ir - nr, 0), min(ir + nr + 1, N_R)))] = -99
    sig["det_db"] = float(det_db)
    return db, cands


def _associate(c, objects):
    best, kind = None, NOISE
    for o in objects:
        db = abs((c["brg"] - o["brg"] + 180) % 360 - 180)
        dr = min(abs(c["r"] - r) for r in o.get("rs", [o["r"]]))   # sous-marin : n'importe lequel de ses trajets
        ext = 150.0 if o["kind"] == SCHOOL else 60.0
        if db < ASSOC_DEG and dr < ASSOC_M + ext and (best is None or dr < best):
            best, kind = dr, o["kind"]
    return kind


def stage2(objects, sig, cands, rng):
    pts = [q for o in objects for q in o["pts"]]
    for c in cands:
        beams, r_edges = patch_grid(c["brg"], max(c["r"], 140.0))
        c["patch_db"] = render(pts, beams, r_edges, sig["hw"], sig["bw_h"], sig["fs"], rng)
        c["truth"] = _associate(c, objects)
    return cands


def add_sas(objects, sig, cands, f0_hz, rng, n_max=3):
    """Image SAS (pour comparaison visuelle, non utilisée par le classifieur) des n_max candidats les plus forts."""
    from .sas import sas_image
    pts = [q for o in objects for q in o["pts"]]
    for c in sorted(cands, key=lambda c: -c["db"])[:n_max]:
        loc = [(r - c["r"], c["r"] * np.radians((b - c["brg"] + 180) % 360 - 180), P) for b, r, P in pts]
        # Le PPI ne localise l'écho qu'à un faisceau près (centaines de mètres en travers) : on centre l'image
        # SAS sur l'écho le plus fort de cette zone, comme on chercherait l'objet dans la bande imagée par le SAS.
        near = [q for q in loc if abs(q[0]) < 128 and abs(q[1]) < c["r"] * np.radians(sig["bw_h"])]
        x0 = float(np.average([q[1] for q in near], weights=[q[2] for q in near])) if near else 0.0
        loc = [(dr, dx - x0, P) for dr, dx, P in loc]
        x, rho, db, info = sas_image(loc, c["r"], f0_hz, sig["pulse"], sig["Tp"], sig["B"], rng)
        info["beam_m"] = c["r"] * np.radians(sig["bw_h"])           # largeur d'un faisceau PPI à cette distance
        info.pop("db_clean")
        c["sas"] = dict(x=x, rho=rho, db=db, **{k: float(v) for k, v in info.items()})


def sas_for_ping(res, seed=0):
    """Image SAS centrée sur le sous-marin du ping (sans leurres), avec la vignette PPI au même endroit."""
    objects, sig, rng = build_scene(res, decoys=False, seed=seed)
    sub = next((o for o in objects if o["kind"] == SUB), None)
    if sub is None:
        return None
    c = dict(brg=sub["brg"], r=sub["r"], db=sub["snr"], truth=SUB)
    stage2(objects, sig, [c], rng)
    add_sas(objects, sig, [c], res["params"]["f0"], rng)
    # même image, en coordonnées Est/Nord (vue de dessus) : on retrouve la forme et l'orientation du sous-marin
    from .sas import sas_image
    pts = [q for o in objects for q in o["pts"]]
    loc = [(r - c["r"], c["r"] * np.radians((b - c["brg"] + 180) % 360 - 180), P) for b, r, P in pts]
    near = [q for q in loc if abs(q[0]) < 128 and abs(q[1]) < c["r"] * np.radians(sig["bw_h"])]
    x0 = float(np.average([q[1] for q in near], weights=[q[2] for q in near])) if near else 0.0
    loc = [(dr, dx - x0, P) for dr, dx, P in loc]
    e, n, db, info = sas_image(loc, c["r"], res["params"]["f0"], sig["pulse"], sig["Tp"], sig["B"], rng,
                               bearing_deg=c["brg"], half=SAS_HALF)
    db0 = info.pop("db_clean")
    geo = dict(east=e, north=n, db=db, db_clean=db0, bearing=float(c["brg"]),
               **{k: float(v) for k, v in info.items()})
    return dict(cands=[c], sig=sig, snr=sub["snr"], capped=sub["capped"], geo=geo)


def classify(cands, ckpt):
    import torch
    from .patches import to_unit
    m, device, val_auc = _load(str(ckpt), Path(ckpt).stat().st_mtime)
    if not cands:
        return val_auc
    x = torch.from_numpy(np.stack([to_unit(c["patch_db"]).astype(np.float32) for c in cands]))[:, None].to(device)
    with torch.no_grad():
        p = torch.softmax(m(x), 1).cpu().numpy()
    for c, pc in zip(cands, p):
        c["probs"] = pc.tolist()
    return val_auc


def analyse(res, decoys=True, seed=0):
    objects, sig, rng = build_scene(res, decoys, seed)
    screen_db, cands = stage1(objects, sig, rng)
    cands = stage2(objects, sig, cands, rng)
    add_sas(objects, sig, cands, res["params"]["f0"], rng)
    out = dict(screen_db=screen_db, cands=cands, sig=sig,
               objects=[dict(kind=o["kind"], brg=o["brg"], r=o["r"], snr=o["snr"], capped=o["capped"]) for o in objects
                        if o["snr"] > 5.0])   # un leurre posé en zone non insonifiée est invisible : on ne le montre pas
    ckpt = find_checkpoint()
    out["ckpt"] = str(ckpt) if ckpt else None
    if ckpt is None:
        out["error"] = ("Aucun modèle de vignettes trouvé (data/ml2*/runs/*/best.pth). "
                        "Lancez ml/generate_patches.py puis ml/train_patches.py. L'étage 1 (CFAR) est affiché seul.")
        return out
    try:
        out["val_auc"] = classify(cands, ckpt)
    except ImportError:
        out["error"] = "PyTorch n'est pas installé dans l'environnement qui lance l'appli."
        return out
    thr, src = sub_threshold(ckpt)
    out.update(thr=thr, thr_source=src)
    for c in cands:
        p = np.asarray(c["probs"])
        c["pred"] = SUB if (thr is not None and p[SUB] >= thr) else int(np.argmax(p if thr is None else
                                                                                  np.where(np.arange(4) == SUB, -1, p)))
    return out


__all__ = ["analyse", "find_checkpoint", "CLASSES", "P_DBRG", "P_DR"]
