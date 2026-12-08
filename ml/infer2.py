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

from .objects import CLASSES, NOISE, SCHOOL, SUB, WRECK, elevation, make, submarine, to_absolute
from .patches import P_DBRG, P_DR, patch_grid, render
from .sas import sas_fast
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


# Modèle retenu pour l'appli : PPI + SAS. L'étude d'ablation (data/ml3/runs/*/eval_vignettes_test.json) montre
# que la profondeur n'apporte rien de plus (Pd 97,9 % contre 98,3 % à Pfa 1 %) : on garde le modèle le plus simple.
PREFERRED_RUN = "ppi+sas"


def find_checkpoint():
    """Modèle de vignettes : data/ml3*/runs/ppi+sas/best.pth s'il existe, sinon le dernier entraîné
    (data/ml2*/runs/*/best.pth ou data/ml3*/runs/*/best.pth), ou None."""
    c = sorted([*(ROOT / "data").glob("ml2*/runs/*/best.pth"), *(ROOT / "data").glob("ml3*/runs/*/best.pth")],
               key=lambda p: p.stat().st_mtime)
    pref = [p for p in c if p.parent.name == PREFERRED_RUN]
    return pref[-1] if pref else (c[-1] if c else None)


def checkpoint_inputs(ckpt=None):
    """Entrées du modèle utilisé par l'appli : ('ppi',), ('ppi', 'sas') ou ('ppi', 'sas', 'depth')."""
    ckpt = ckpt or find_checkpoint()
    if ckpt is None:
        return ()
    try:
        import torch
        cfg = torch.load(str(ckpt), map_location="cpu").get("config", {})
        if cfg.get("model") == "FusionCNN":
            return tuple(cfg["inputs"])
        return ("ppi",)
    except Exception:
        name = Path(ckpt).parent.name
        return tuple(k for k in ("ppi", "sas", "depth") if k in name) or ("ppi",)


def sub_threshold(ckpt, pfa=0.05):
    """Seuil de Neyman-Pearson sur P(sous-marin) : la valeur que ne dépassent que `pfa` (5 % ou 1 %) des
    non-sous-marins du jeu de test, lue dans eval_vignettes_*.json ; sinon None (classe la plus probable)."""
    key = f"seuil_a_pfa_{pfa:g}"
    for e in sorted(Path(ckpt).parent.glob("eval_vignettes_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        d = json.loads(e.read_text(encoding="utf-8"))["detecteurs"].get("CNN", {})
        if key in d:
            return float(d[key]), e.name
    return None, None


@lru_cache(maxsize=2)
def _load(ckpt_str, mtime):
    import torch
    from .model_patch import build_model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st = torch.load(ckpt_str, map_location=device)
    m = build_model(st.get("config", {})).to(device)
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
    return [(p[0], p[1], p[2] * f, *p[3:]) for p in pts], snr, True


def return_elevation(retour, z_obj, z_sonar, z_bottom, r):
    """Angle vertical d'arrivée du trajet de retour « nSmF » (n rebonds en surface, m sur le fond),
    par la méthode des images (fond plat, sans réfraction)."""
    nS, nF = int(retour.split("S")[0]), int(retour.split("S")[1].rstrip("F"))
    if nS == nF == 0:
        z_img = z_obj
    elif nF > nS:                                   # dernier rebond sur le fond : arrive par en dessous
        z_img = 2 * nF * z_bottom - z_obj
    elif nS > nF:                                   # dernier rebond en surface : arrive par au-dessus
        z_img = -(2 * nF * z_bottom + z_obj)
    else:
        z_img = 2 * nF * z_bottom + z_obj
    return float(np.arctan2(z_img - z_sonar, r))


def build_scene(res, decoys=True, seed=0):
    """Objets du ping (positions absolues, puissances / bruit) + vérité terrain."""
    rng = np.random.default_rng(seed)
    scene = Scene(res, None, rng)
    noise = scene.noise_mf
    objects = []
    r_sub = C * max(res["arrivals"], key=lambda a: a["level"])["t"] / 2.0 if res["arrivals"] else res["geo"]["dist"]
    R = float(np.clip(r_sub + 2000.0, R_MIN_SCREEN, 25000.0))
    # sous-marin : forme commune (ml/objects.py), une copie par trajet réel du ping
    z_sonar = float(res["params"].get("z_src", 7.0))
    z_sub = float(res["stamp"]["sub"]["depth"])
    zb_sub = scene.bottom_at(res["geo"]["dist"])
    if res["arrivals"]:
        shape, info = submarine(rng, length=100.0, aspect=res["geo"]["aspect"])
        pts = []
        for a in res["arrivals"]:
            el = return_elevation(a["retour"], z_sub, z_sonar, zb_sub, res["geo"]["dist"])
            pts += to_absolute(shape, scene.brg_sub, C * a["t"] / 2.0, 10 ** (a["level"] / 10.0) / noise, elev=el)
        a0 = max(res["arrivals"], key=lambda a: a["level"])
        objects.append(dict(kind=SUB, brg=scene.brg_sub % 360, r=C * a0["t"] / 2.0, pts=pts, z=z_sub, z_bottom=zb_sub,
                            rs=[C * a["t"] / 2.0 for a in res["arrivals"]],   # un écho par trajet
                            paths=[f"aller {a['aller']}, retour {a['retour']}" for a in res["arrivals"]],
                            main=res["arrivals"].index(a0)))
    if decoys:
        for kind, n in ((WRECK, rng.integers(1, 3)), (SCHOOL, rng.integers(1, 3))):
            for _ in range(int(n)):
                brg, r = rng.uniform(0, 360), rng.uniform(900, min(R, 9000.0) - 400)
                z = scene.bottom_at(r) - 3.0 if kind == WRECK else rng.uniform(15, max(20, min(200, scene.bottom_at(r) - 10)))
                ts = rng.uniform(5, 20) if kind == WRECK else rng.uniform(-10, 12)
                r_app, P = scene.echo_at(r, z, ts)
                rel, _ = make(kind, rng)
                zb = scene.bottom_at(r)
                objects.append(dict(kind=kind, brg=brg, r=r_app, z=z, z_bottom=zb, pts=to_absolute(
                    rel, brg, r_app, P / noise, elev=lambda path, z=z, zb=zb, r=r: elevation(path, z, z_sonar, zb, r))))
    for o in objects:
        o["pts"], o["snr"], o["capped"] = _cap(o["pts"])
    p = res["params"]
    sig = dict(R=R, hw=scene.half_width, fs=scene.fs, bw_h=scene.bw_h, pulse=p["pulse"], Tp=p["Tp"], B=p["B"],
               noise_added=scene.noise_added, z_sonar=z_sonar, f0=p["f0"], bottom=scene.bottom_at)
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
    """Vérité d'un candidat. Pour le sous-marin, chaque trajet (direct, rebond surface, rebond fond…) donne son
    propre écho, à sa propre distance : c["sub_path"] dit lequel, c["ghost"] = True si ce n'est pas l'écho
    principal (copie due aux trajets multiples, plus loin et plus faible)."""
    best, kind = None, NOISE
    c.pop("sub_path", None)
    c["ghost"] = False
    for o in objects:
        db = abs((c["brg"] - o["brg"] + 180) % 360 - 180)
        rs = o.get("rs", [o["r"]])
        k = int(np.argmin([abs(c["r"] - r) for r in rs]))           # sous-marin : n'importe lequel de ses trajets
        dr = abs(c["r"] - rs[k])
        ext = 150.0 if o["kind"] == SCHOOL else 60.0
        if db < ASSOC_DEG and dr < ASSOC_M + ext and (best is None or dr < best):
            best, kind = dr, o["kind"]
            if "paths" in o:
                main_r = rs[o["main"]]
                c["sub_path"] = o["paths"][k]
                c["ghost"] = abs(rs[k] - main_r) > ASSOC_M + ext
            else:
                c.pop("sub_path", None)
                c["ghost"] = False
    return kind


def stage2(objects, sig, cands, rng):
    pts = [q for o in objects for q in o["pts"]]
    for c in cands:
        beams, r_edges = patch_grid(c["brg"], max(c["r"], 140.0))
        c["patch_db"] = render(pts, beams, r_edges, sig["hw"], sig["bw_h"], sig["fs"], rng)
        c["truth"] = _associate(c, objects)
        # SAS interférométrique autour du candidat (même calcul que pour le jeu d'entraînement)
        loc = [(r - c["r"], c["r"] * np.radians((b - c["brg"] + 180) % 360 - 180), P, e) for b, r, P, e in pts]
        c["z_bottom"] = float(sig["bottom"](c["r"]))
        c["sas_db"], c["z_est"], _ = sas_fast(loc, c["r"], sig["f0"], sig["pulse"], sig["Tp"], sig["B"], rng,
                                              z_sonar=sig["z_sonar"], bw_h_deg=sig["bw_h"], z_bottom=c["z_bottom"])
    return cands


def add_sas(objects, sig, cands, f0_hz, rng, n_max=3):
    """Image SAS (pour comparaison visuelle, non utilisée par le classifieur) des n_max candidats les plus forts."""
    from .sas import sas_image
    pts = [q for o in objects for q in o["pts"]]
    for c in sorted(cands, key=lambda c: -c["db"])[:n_max]:
        loc = [(r - c["r"], c["r"] * np.radians((b - c["brg"] + 180) % 360 - 180), P, e) for b, r, P, e in pts]
        # Le PPI ne localise l'écho qu'à un faisceau près (centaines de mètres en travers) : on centre l'image
        # SAS sur l'écho le plus fort de cette zone, comme on chercherait l'objet dans la bande imagée par le SAS.
        near = [q for q in loc if abs(q[0]) < 128 and abs(q[1]) < c["r"] * np.radians(sig["bw_h"])]
        x0 = float(np.average([q[1] for q in near], weights=[q[2] for q in near])) if near else 0.0
        loc = [(dr, dx - x0, P, e) for dr, dx, P, e in loc]
        x, rho, db, info = sas_image(loc, c["r"], f0_hz, sig["pulse"], sig["Tp"], sig["B"], rng)
        info["beam_m"] = c["r"] * np.radians(sig["bw_h"])           # largeur d'un faisceau PPI à cette distance
        c["sas"] = dict(x=x, rho=rho, db=db, **{k: float(v) for k, v in info.items()
                                               if np.isscalar(v)})


def find_echoes(east, north, db, max_echoes=4):
    """Les échos les plus forts de l'image SAS (au moins 15 dB, à moins de 20 dB du plus fort)."""
    d = db.copy()
    out = []
    top = d.max()
    while len(out) < max_echoes:
        i, j = np.unravel_index(np.argmax(d), d.shape)
        if d[i, j] < max(15.0, top - 20.0):
            break
        out.append(dict(east=float(east[j]), north=float(north[i]), db=float(db[i, j])))
        d[max(i - 20, 0):i + 21, max(j - 20, 0):j + 21] = -99       # on passe à l'écho suivant
    return out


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
    loc = [(r - c["r"], c["r"] * np.radians((b - c["brg"] + 180) % 360 - 180), P, e) for b, r, P, e in pts]
    near = [q for q in loc if abs(q[0]) < 128 and abs(q[1]) < c["r"] * np.radians(sig["bw_h"])]
    x0 = float(np.average([q[1] for q in near], weights=[q[2] for q in near])) if near else 0.0
    loc = [(dr, dx - x0, P, e) for dr, dx, P, e in loc]
    e, n, db, info = sas_image(loc, c["r"], res["params"]["f0"], sig["pulse"], sig["Tp"], sig["B"], rng,
                               bearing_deg=c["brg"], half=SAS_HALF, z_sonar=sig["z_sonar"], record_raw=True)
    info.pop("db_clean")
    info.pop("depth")
    raw = {k: info.pop(k) for k in ("raw_db", "raw_r", "raw_u")}
    # données brutes replacées dans les mêmes axes Est/Nord que l'image traitée : chaque ping est la ligne
    # de distance mesurée depuis sa position sur la route (pas encore d'addition des pings)
    b = np.radians(c["brg"])
    E, N = np.meshgrid(e, n)
    rho = E * np.sin(b) + N * np.cos(b)
    xt = E * np.cos(b) - N * np.sin(b)
    ku = np.clip(np.round((xt - raw["raw_u"][0]) / (raw["raw_u"][1] - raw["raw_u"][0])).astype(int),
                 0, len(raw["raw_u"]) - 1)
    kr = np.clip(np.round((rho - raw["raw_r"][0]) / (raw["raw_r"][1] - raw["raw_r"][0])).astype(int),
                 0, len(raw["raw_r"]) - 1)
    raw_en = raw["raw_db"][ku, kr]
    raw_en[(xt < raw["raw_u"][0]) | (xt > raw["raw_u"][-1])] = np.nan
    # profondeur de chaque écho : antenne verticale (formation de voies en site) autour de l'écho
    from .sas import array_depth
    lam = C / res["params"]["f0"]
    gain = 0.73 * info["n"]
    echoes = []
    for ec in find_echoes(e, n, db):
        rho0 = ec["east"] * np.sin(b) + ec["north"] * np.cos(b)
        x_0 = ec["east"] * np.cos(b) - ec["north"] * np.sin(b)
        est = array_depth(loc, rho0, x_0, c["r"], lam, max(info["res_r"], 0.5), info["res_az"], sig["z_sonar"],
                          sub["z_bottom"], gain, rng)
        ec.update(z_est=est["z_est"], direct=est["direct"], peaks=est["peaks"], scan=est["scan"])
        echoes.append(ec)
    geo = dict(east=e, north=n, db=db, bearing=float(c["brg"]), raw=raw, raw_en=raw_en,
               **{k: float(v) for k, v in info.items()})
    geo.update(echoes=echoes, z_true=sub["z"], z_bottom=sub["z_bottom"], z_sonar=sig["z_sonar"])
    return dict(cands=[c], sig=sig, snr=sub["snr"], capped=sub["capped"], geo=geo)


def classify(cands, ckpt):
    import torch
    from .patches import to_unit
    m, device, val_auc = _load(str(ckpt), Path(ckpt).stat().st_mtime)
    if not cands:
        return val_auc
    from .model_patch import model_inputs
    from .sas import depth_features, sas_to_unit
    x = torch.from_numpy(np.stack([to_unit(c["patch_db"]).astype(np.float32) for c in cands]))[:, None].to(device)
    sa = torch.from_numpy(np.stack([sas_to_unit(c["sas_db"]).astype(np.float32) for c in cands]))[:, None].to(device)
    f = torch.from_numpy(np.stack([depth_features(c["z_est"], c["z_bottom"]) for c in cands])).to(device)
    with torch.no_grad():
        p = torch.softmax(m(**model_inputs(m, x, sa, f)), 1).cpu().numpy()
    for c, pc in zip(cands, p):
        c["probs"] = pc.tolist()
    return val_auc


def analyse(res, decoys=True, seed=0, pfa=0.05):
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
    thr, src = sub_threshold(ckpt, pfa)
    out.update(thr=thr, thr_source=src, pfa=pfa)
    for c in cands:
        p = np.asarray(c["probs"])
        c["pred"] = SUB if (thr is not None and p[SUB] >= thr) else int(np.argmax(p if thr is None else
                                                                                  np.where(np.arange(4) == SUB, -1, p)))
    return out


__all__ = ["analyse", "find_checkpoint", "CLASSES", "P_DBRG", "P_DR"]
