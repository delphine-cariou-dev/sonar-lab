"""
Génère un jeu de VIGNETTES haute résolution (v2) : 4 classes équilibrées
(bruit, sous-marin, épave, banc de poissons).

    python ml/generate_patches.py data/ml2/train --n 24000 --seed 0
    python ml/generate_patches.py data/ml2/val   --n 4000  --seed 1
    python ml/generate_patches.py data/ml2/test  --n 4000  --seed 2

Chaque vignette (32 faisceaux de 1° × 64 cases de 4 m) est centrée, à quelques
mètres près, sur un objet — ou sur du bruit (fausse alarme du CFAR).
Tirages aléatoires :
  * type d'impulsion : CW 100 ms (coque), LFM 200 ms / 1 kHz (coque), LFM 1 s / 500 Hz (remorqué) ;
  * distance 1-15 km (l'étendue en relèvement d'un objet en dépend) ;
  * RSB total de l'objet : 14-55 dB, MÊME plage pour toutes les classes ;
  * 25 % des vignettes contiennent un second objet (leurre) en bordure.
Pas de tracé de rayons ici : la propagation fixe les niveaux en pratique, mais le
classifieur doit reconnaître les formes à TOUS les niveaux. (L'interface, elle,
place les objets avec les niveaux physiques du ping.)

Sortie : <dossier>/data.npz (X [n, 32, 64] float16, y, métadonnées), meta.json, apercu.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.objects import CLASSES, NOISE, SCHOOL, SUB, WRECK, make, to_absolute  # noqa: E402
from ml.patches import (PB, PR, PULSES, fs_of, half_width, patch_grid, render, to_unit)  # noqa: E402

BW_H = 10.0
SNR_RANGE = (14.0, 55.0)


def one_patch(kind, rng):
    pt = int(rng.choice([0, 1, 2], p=[0.25, 0.40, 0.35]))
    P = PULSES[pt]
    hw = half_width(P["pulse"], P["Tp"], P["B"])
    fs = fs_of(P["pulse"], P["Tp"], P["B"])
    r0 = rng.uniform(1000.0, 15000.0)
    brg0 = 0.0
    # centre de la vignette = position du candidat CFAR, légèrement décalée de l'objet
    r_c = r0 + rng.uniform(-40.0, 40.0)
    b_c = brg0 + rng.uniform(-3.0, 3.0)
    pts, info, snr = [], dict(length=np.nan, aspect=np.nan), np.nan
    if kind != NOISE:
        rel, info = make(kind, rng)
        snr = rng.uniform(*SNR_RANGE)
        pts += to_absolute(rel, brg0, r0, 10 ** (snr / 10.0))
    if rng.random() < 0.25:                               # leurre voisin, en bordure
        k2 = int(rng.choice([WRECK, SCHOOL]))
        rel2, _ = make(k2, rng)
        side = rng.choice([-1, 1])
        pts += to_absolute(rel2, b_c + side * rng.uniform(6, 14), r_c + rng.uniform(-110, 110),
                           10 ** (rng.uniform(*SNR_RANGE) / 10.0))
    beams, r_edges = patch_grid(b_c, r_c)
    db = render(pts, beams, r_edges, hw, BW_H, fs, rng)
    return to_unit(db), dict(pulse=pt, r=r0, snr=snr, length=info["length"], aspect=info["aspect"])


def preview(X, y, meta, path, per_class=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from ml.patches import from_unit
    cmap = LinearSegmentedColormap.from_list("s", ["#000a04", "#022b14", "#0a8a3c", "#8dfc5e", "#fffbd1"])
    fig, axs = plt.subplots(4, per_class, figsize=(2.4 * per_class, 7.2), facecolor="#0a1020")
    for c in range(4):
        idx = np.nonzero(y == c)[0][:per_class]
        for j, i in enumerate(idx):
            ax = axs[c, j]
            ax.imshow(from_unit(X[i]), origin="lower", aspect="auto", cmap=cmap, vmin=-3, vmax=30,
                      extent=[-128, 128, -16, 16])
            sub = PULSES[int(meta["pulse"][i])]["nom"].split(" ")[1]
            t = CLASSES[c] + (f" · {meta['snr'][i]:.0f} dB · {sub}" if c else f" · {sub}")
            ax.set_title(t, color="#22d3ee" if c == 1 else "#cbd5e1", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Vignettes : distance horizontale (256 m) × relèvement vertical (32°) · couleur = dB au-dessus du bruit",
                 color="w", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=85, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=24000, help="nombre total de vignettes (4 classes équilibrées)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    y = np.tile(np.arange(4), a.n // 4 + 1)[:a.n]
    rng.shuffle(y)
    X = np.zeros((a.n, PB, PR), dtype=np.float16)
    meta = {k: np.zeros(a.n) for k in ("pulse", "r", "snr", "length", "aspect")}
    for i, kind in enumerate(y):
        X[i], m = one_patch(int(kind), rng)
        for k in meta:
            meta[k][i] = m[k]
        if (i + 1) % 4000 == 0:
            print(f"  {i + 1}/{a.n} vignettes ({time.time() - t0:.0f} s)")
    np.savez_compressed(out / "data.npz", X=X, y=y.astype(np.int8), **meta)
    (out / "meta.json").write_text(json.dumps(dict(
        n=a.n, seed=a.seed, classes=CLASSES, patch=[PB, PR], pas=["1°", "4 m"], snr_db=SNR_RANGE,
        impulsions={k: v["nom"] for k, v in PULSES.items()},
        valeurs="(RSB_dB + 5) / 55 bornées à [0, 1]"), indent=2, ensure_ascii=False), encoding="utf-8")
    preview(X, y, meta, out / "apercu.png")
    print(f"✔ {a.n} vignettes -> {out / 'data.npz'} ({(out / 'data.npz').stat().st_size / 1e6:.0f} Mo) "
          f"en {time.time() - t0:.0f} s · aperçu : {out / 'apercu.png'}")


if __name__ == "__main__":
    main()
