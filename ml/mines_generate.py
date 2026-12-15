"""
Jeu de vignettes pour le classifieur de chasse aux mines.

    python ml/mines_generate.py data/mines --train 1500 --val 300 --test 300 --workers 8

Chaque levé simulé tire au hasard : fond (sable, rides, roches), altitude 6-20 m, fréquence 100-400 kHz,
SAS ou latéral, 1 à 4 mines, 2 à 8 rochers, et l'image depuis 4 passes. Chaque détection de la chaîne
classique (ombre) donne une vignette 64 × 96 (reflet + ombre) et 6 mesures. Étiquette : 1 si la détection
tombe sur une mine, 0 sinon (rocher ou fond). Les graines ne se recouvrent pas entre train, val et test.
En train et val, on ne garde que --cap-fond détections de fond par passe (sinon le fond rocheux domine) ;
en test on garde tout, pour mesurer le vrai taux de fausses alarmes.

Écrit <dossier>/{train,val,test}/data.npz : X [N,64,96] (int8, ×127), F [N,6], y [N], kind [N] (0 fond, 1 rocher, 2 mine),
seabed [N], survey [N], obj [N] (indice de l'objet vrai, -1 pour le fond), rule [N] (1 si les règles disent mine).
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonar_tp.mines import associate, features, snippet, survey  # noqa: E402

SEABEDS = ("sable", "rides", "roches")
SEED0 = {"train": 0, "val": 1_000_000, "test": 2_000_000}


def one(seed, cap_fond=None):
    rng = np.random.default_rng(seed + 7)
    sb = int(rng.integers(3))
    alt = float(rng.uniform(6, 20))
    sv = survey(SEABEDS[sb], int(rng.integers(1, 5)), int(rng.integers(2, 9)), altitude=alt,
                f_khz=float(rng.choice([100, 200, 300, 400])), sas=bool(rng.integers(2)), seed=seed, n_views=4)
    X, F, y, kind, obj, rule = [], [], [], [], [], []
    for v in sv["views"]:
        n_fond = 0
        for c in rng.permutation(v["cands"]) if cap_fond else v["cands"]:
            t = associate(dict(x=c["wx"], y=c["wy"]), sv["objs"])
            k = 0 if t is None else (1 if t["kind"] == "rock" else 2)
            if k == 0 and cap_fond:
                n_fond += 1
                if n_fond > cap_fond:                               # le fond rocheux donne des dizaines
                    continue                                        # d'ombres par passe : on en garde quelques-unes
            X.append(np.round(snippet(v["img"]["proc_db"], c) * 127).astype(np.int8))
            F.append(features(c, alt))
            y.append(int(k == 2)); kind.append(k)
            obj.append(-1 if t is None else sv["objs"].index(t))
            rule.append(int(c["label"] == "objet type mine"))
    n = len(y)
    return (np.array(X).reshape(n, 64, 96), np.array(F).reshape(n, 6), np.array(y), np.array(kind),
            np.full(n, sb), np.full(n, seed), np.array(obj), np.array(rule))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cap-fond", type=int, default=5, help="détections de fond gardées par passe (train, val)")
    a = ap.parse_args()
    for split, n in (("train", a.train), ("val", a.val), ("test", a.test)):
        t = time.time()
        seeds = list(range(SEED0[split], SEED0[split] + n))
        cap = None if split == "test" else a.cap_fond               # test : toutes les détections (vrai taux de FA)
        with Pool(a.workers) as pool:
            parts = pool.starmap(one, [(sd, cap) for sd in seeds], chunksize=4)
        cols = [np.concatenate([p[i] for p in parts]) for i in range(8)]
        d = Path(a.out) / split
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "data.npz", **dict(zip(("X", "F", "y", "kind", "seabed", "survey", "obj", "rule"), cols)))
        y = cols[2]
        print(f"{split}: {n} levés, {len(y)} vignettes ({int(y.sum())} mines, "
              f"{int((cols[3] == 1).sum())} rochers, {int((cols[3] == 0).sum())} fond) en {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
