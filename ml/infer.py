"""
Inférence du CNN sur le ping courant de l'interface.

  1. le ping simulé est converti en image PPI polaire 128×128, exactement
     comme à l'entraînement (ml.synth) ; on peut y ajouter des leurres ;
  2. le CNN donne la probabilité « sous-marin présent » ;
  3. Grad-CAM indique les zones de l'image qui ont pesé dans la décision :
     gradient du score par rapport à la dernière carte de caractéristiques,
     moyenné par canal (poids), combinaison pondérée des canaux, ReLU ;
  4. la référence CFAR est appliquée à la même image (maximum du RSB local).

Les seuils de décision viennent, s'ils existent, de l'évaluation sur le jeu de
test (eval_test.json, seuil à Pfa = 5 %) ; sinon 0,5 pour le CNN.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .synth import (DB_MAX, DB_MIN, N_BRG, N_RNG, R_IMG, Scene, _attenuate, _school, _sub_scatterers, _wreck,
                    render)

TRAIN_SNR = (16.0, 36.0)   # plage de RSB des objets vue à l'entraînement (ml/synth.make_images)

ROOT = Path(__file__).resolve().parents[1]


def find_checkpoint():
    """Dernier best.pth entraîné (data/ml*/runs/*/best.pth), ou None."""
    cands = sorted((p for p in (ROOT / "data").glob("ml*/runs/*/best.pth") if not p.parts[-4].startswith("ml2")),
                   key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def thresholds(ckpt):
    """Seuils CNN et CFAR à Pfa = 5 % lus dans l'évaluation la plus récente du modèle, si elle existe."""
    evals = sorted(Path(ckpt).parent.glob("eval_*.json"), key=lambda p: p.stat().st_mtime)
    for e in reversed(evals):
        d = json.loads(e.read_text(encoding="utf-8"))["detecteurs"]
        cnn = d.get("CNN", {}).get("seuil_a_pfa_0.05")
        cfar = d.get("CFAR (max de l'image)", {}).get("seuil_a_pfa_0.05")
        if cnn is not None:
            return float(cnn), (float(cfar) if cfar is not None else None), e.name
    return 0.5, None, None


@lru_cache(maxsize=2)
def _load(ckpt_str, mtime):
    import torch
    from .model import SonarCNN
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SonarCNN().to(device)
    state = torch.load(ckpt_str, map_location=device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model, device, float(state.get("val_auc", np.nan))


def image_from_ping(res, sub, decoys=True, seed=0, train_levels=True):
    """Image normalisée [N_BRG, N_RNG] dans [0, 1] + vérité terrain (positions en cases).

    train_levels=True : chaque objet est ramené dans la plage de RSB vue à l'entraînement
    (comme dans ml/synth.make_images). Sinon : niveaux physiques du ping, qui peuvent être
    hors distribution pour le réseau (écho saturé, leurres invisibles...).
    """
    rng = np.random.default_rng(seed)
    scene = Scene(res, sub, rng)
    noise = scene.noise_mf

    def level(p):
        """Niveau physique du ping, PLAFONNÉ à la plage d'entraînement si demandé.

        (On ne tire pas au hasard comme dans le jeu de données : on garde la hiérarchie réelle
        des échos ; un écho fort reste au sommet de la plage, un écho faible reste faible.)"""
        if not p:
            return p, np.nan
        snr = 10 * np.log10(sum(q[2] for q in p) / noise)
        if not train_levels or snr <= TRAIN_SNR[1]:
            return p, snr
        f = 10 ** ((TRAIN_SNR[1] - snr) / 10.0)
        return [(b, r, P * f) for b, r, P in p], TRAIN_SNR[1]

    pts, sub_snr = level(_sub_scatterers(scene, rng, 0.0))
    snrs = [sub_snr]
    objs = []
    if decoys:
        for maker, n in ((_wreck, rng.integers(1, 3)), (_school, rng.integers(1, 3))):
            for _ in range(n):
                p, info = maker(scene, rng)
                p, snr = level(p)
                pts += p
                snrs.append(snr)
                objs.append(dict(info, snr=snr))
    img_db = render(scene, pts, rng)
    img = np.clip((img_db - DB_MIN) / (DB_MAX - DB_MIN), 0, 1).astype(np.float32)
    a0 = max(res["arrivals"], key=lambda a: a["level"]) if res["arrivals"] else None
    truth = dict(sub_brg=res["geo"]["bearing"],
                 sub_r=(1500.0 * a0["t"] / 2.0) if a0 else res["geo"]["dist"],
                 in_image=bool(a0 and 1500.0 * a0["t"] / 2.0 < R_IMG),
                 # on ne montre que les leurres réellement visibles (un leurre en zone non couverte est éteint)
                 decoys=[dict(kind=o["kind"], brg=o["brg"] % 360, r=o["r"], snr=o["snr"]) for o in objs
                         if np.isfinite(o["snr"]) and o["snr"] > 5.0 and o["r"] < R_IMG],
                 sub_snr=float(sub_snr), train_levels=bool(train_levels), noise_added=bool(scene.noise_added))
    # hors distribution : un objet au-dessus de la plage d'entraînement, ou le sous-marin très en dessous
    finite = [x for x in snrs if np.isfinite(x)]
    truth["ood"] = bool(finite and (max(finite) > TRAIN_SNR[1] + 3 or sub_snr < TRAIN_SNR[0] - 6))
    return img, img_db, truth


def predict(img, ckpt):
    """Probabilité CNN + carte Grad-CAM [N_BRG, N_RNG] dans [0, 1]."""
    import torch
    import torch.nn.functional as F
    model, device, val_auc = _load(str(ckpt), Path(ckpt).stat().st_mtime)
    x = torch.from_numpy(img)[None, None].to(device)
    f = model.features(x)
    f.retain_grad()
    g = torch.cat([f.amax(dim=(2, 3)), f.mean(dim=(2, 3))], 1)
    logit = model.head(g).squeeze(1)
    model.zero_grad()
    logit.sum().backward()
    w = f.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * f).sum(1, keepdim=True))
    # Agrandissement en respectant la continuité 359° -> 0° : on recolle une rangée de chaque côté
    # en relèvement (padding circulaire) avant l'interpolation, puis on recoupe.
    h = cam.shape[2]
    cam = torch.cat([cam[:, :, -1:], cam, cam[:, :, :1]], dim=2)
    big = F.interpolate(cam, size=(N_BRG * (h + 2) // h, N_RNG), mode="bilinear", align_corners=False)
    pad = (big.shape[2] - N_BRG) // 2
    cam = big[0, 0, pad:pad + N_BRG]
    cam = cam.detach().cpu().numpy()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return float(torch.sigmoid(logit).item()), cam, val_auc


def analyse(res, sub, decoys=True, seed=0, train_levels=True):
    """Analyse complète d'un ping. Retourne un dict (ou une erreur lisible)."""
    ckpt = find_checkpoint()
    img, img_db, truth = image_from_ping(res, sub, decoys, seed, train_levels)
    out = dict(img=img, img_db=img_db, truth=truth, ckpt=str(ckpt) if ckpt else None)
    k = int(np.argmax(img_db))
    out["cfar"] = dict(score=float(img.max()), max_db=float(img_db.max()),
                       brg_bin=int(k // N_RNG), rng_bin=int(k % N_RNG))
    if ckpt is None:
        out["error"] = ("Aucun modèle entraîné trouvé (data/ml*/runs/*/best.pth). "
                        "Lancez d'abord ml/generate.py puis ml/train.py.")
        return out
    try:
        prob, cam, val_auc = predict(img, ckpt)
    except ImportError:
        out["error"] = "PyTorch n'est pas installé dans l'environnement qui lance l'appli."
        return out
    thr_cnn, thr_cfar, src = thresholds(ckpt)
    out.update(prob=prob, cam=cam, val_auc=val_auc, thr_cnn=thr_cnn, thr_cfar=thr_cfar, thr_source=src)
    return out


@lru_cache(maxsize=2)
def _train_set(path_str, mtime):
    d = np.load(path_str)
    return d["X"], d["y"], d["brg_bin"], d["rng_bin"], d["n_false"]


def train_examples(ckpt, n=4, seed=0):
    """Quelques images du jeu d'entraînement du modèle (moitié avec sous-marin), en dB."""
    if ckpt is None:
        return []
    path = Path(ckpt).parents[2] / "train" / "data.npz"
    if not path.exists():
        return []
    X, y, bb, rb, nf = _train_set(str(path), path.stat().st_mtime)
    rng = np.random.default_rng(seed)
    pos, neg = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    idx = list(rng.choice(pos, n // 2, replace=False)) + list(rng.choice(neg, n - n // 2, replace=False))
    return [dict(db=np.asarray(X[i], dtype=float) * (DB_MAX - DB_MIN) + DB_MIN, present=int(y[i]),
                 brg_bin=int(bb[i]), rng_bin=int(rb[i]), n_false=int(nf[i])) for i in idx]
