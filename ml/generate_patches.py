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

Pour chaque vignette, trois entrées (v3) :
  X : vignette PPI (32 faisceaux de 1° × 64 cases de 4 m) ;
  S : vignette SAS (64 × 64 pixels de 2 m), formée autour du candidat ;
  F : profondeur estimée par une antenne verticale (formation de voies en site), profondeur du fond
      (bathymétrie) et hauteur au-dessus du fond.
La profondeur de chaque objet dépend de sa classe : épave posée sur le fond, sous-marin entre 15 m
et le fond, banc n'importe où dans la colonne d'eau. Fond tiré entre 60 et 3 000 m.

Sortie : <dossier>/data.npz (X, S, F, y, métadonnées), meta.json, apercu.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.objects import CLASSES, NOISE, SCHOOL, SUB, WRECK, add_lloyd, elevation, make, to_absolute  # noqa: E402
from ml.patches import (PB, PR, PULSES, fs_of, half_width, patch_grid, render, to_unit)  # noqa: E402
from ml.sas import SAS_N, depth_features, sas_fast, sas_to_unit  # noqa: E402

BW_H = 10.0
SNR_RANGE = (14.0, 55.0)


def object_depth(kind, z_bottom, rng):
    """Profondeur d'un objet selon sa classe : c'est l'information que l'interférométrie apporte au réseau."""
    if kind == SUB:
        return rng.uniform(15.0, max(20.0, min(z_bottom - 15.0, 500.0)))
    if kind == WRECK:
        return z_bottom - rng.uniform(1.0, 6.0)                     # posée sur le fond
    return rng.uniform(5.0, max(10.0, min(z_bottom - 5.0, 300.0)))  # banc : n'importe où dans la colonne d'eau


def one_patch(kind, rng):
    pt = int(rng.choice([0, 1, 2], p=[0.25, 0.40, 0.35]))
    P = PULSES[pt]
    hw = half_width(P["pulse"], P["Tp"], P["B"])
    fs = fs_of(P["pulse"], P["Tp"], P["B"])
    z_bottom = float(np.exp(rng.uniform(np.log(60.0), np.log(3000.0))))
    lo = min(50.0, 0.4 * z_bottom)                                   # remorqué : entre 50 et 300 m, sous le fond -20 m
    z_sonar = P["z_sonar"] if P["z_sonar"] is not None else rng.uniform(lo, max(lo + 1.0, min(300.0, z_bottom - 20.0)))
    r0 = rng.uniform(1000.0, 15000.0)
    brg0 = 0.0
    # centre de la vignette = position du candidat CFAR, légèrement décalée de l'objet
    r_c = r0 + rng.uniform(-40.0, 40.0)
    b_c = brg0 + rng.uniform(-3.0, 3.0)
    pts, info, snr, z_obj = [], dict(length=np.nan, aspect=np.nan), np.nan, np.nan

    def elev_fn(z):
        return lambda path: elevation(path, z, z_sonar, z_bottom, r0)
    if kind != NOISE:
        rel, info = make(kind, rng)
        snr = rng.uniform(*SNR_RANGE)
        z_obj = object_depth(kind, z_bottom, rng)
        rel = add_lloyd(rel, z_obj, z_sonar, r0, rng)
        pts += to_absolute(rel, brg0, r0, 10 ** (snr / 10.0), elev=elev_fn(z_obj))
    if rng.random() < 0.25:                               # leurre voisin, en bordure
        k2 = int(rng.choice([WRECK, SCHOOL]))
        rel2, _ = make(k2, rng)
        z2 = object_depth(k2, z_bottom, rng)
        rel2 = add_lloyd(rel2, z2, z_sonar, r0, rng)
        side = rng.choice([-1, 1])
        pts += to_absolute(rel2, b_c + side * rng.uniform(6, 14), r_c + rng.uniform(-110, 110),
                           10 ** (rng.uniform(*SNR_RANGE) / 10.0), elev=elev_fn(z2))
    beams, r_edges = patch_grid(b_c, r_c)
    db = render(pts, beams, r_edges, hw, BW_H, fs, rng)
    # SAS interférométrique autour du candidat : image + profondeur estimée
    loc = [(r - r_c, r_c * np.radians(b - b_c), p_, e) for b, r, p_, e in pts]
    sdb, z_est, _ = sas_fast(loc, r_c, P["f0"], P["pulse"], P["Tp"], P["B"], rng, z_sonar=z_sonar, bw_h_deg=BW_H,
                             z_bottom=z_bottom)
    return (to_unit(db), sas_to_unit(sdb), depth_features(z_est, z_bottom),
            dict(pulse=pt, r=r0, snr=snr, length=info["length"], aspect=info["aspect"], z_obj=z_obj,
                 z_bottom=z_bottom, z_est=z_est, z_sonar=z_sonar))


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
    S = np.zeros((a.n, SAS_N, SAS_N), dtype=np.float16)
    F = np.zeros((a.n, 3), dtype=np.float32)
    meta = {k: np.zeros(a.n) for k in ("pulse", "r", "snr", "length", "aspect", "z_obj", "z_bottom", "z_est",
                                        "z_sonar")}
    for i, kind in enumerate(y):
        X[i], S[i], F[i], m = one_patch(int(kind), rng)
        for k in meta:
            meta[k][i] = m[k]
        if (i + 1) % 4000 == 0:
            print(f"  {i + 1}/{a.n} vignettes ({time.time() - t0:.0f} s)")
    np.savez_compressed(out / "data.npz", X=X, S=S, F=F, y=y.astype(np.int8), **meta)
    (out / "meta.json").write_text(json.dumps(dict(
        n=a.n, seed=a.seed, classes=CLASSES, patch=[PB, PR], pas=["1°", "4 m"], snr_db=SNR_RANGE,
        impulsions={k: v["nom"] for k, v in PULSES.items()},
        valeurs="(RSB_dB + 5) / 55 bornées à [0, 1]",
        entrees=dict(X="vignette PPI 32 faisceaux × 64 cases de 4 m",
                     S="vignette SAS 64 × 64 pixels de 2 m (distance × travers), (dB + 5) / 80",
                     F="profondeur estimée (km), fond (km), hauteur au-dessus du fond (hm)")),
        indent=2, ensure_ascii=False), encoding="utf-8")
    preview(X, y, meta, out / "apercu.png")
    print(f"✔ {a.n} vignettes -> {out / 'data.npz'} ({(out / 'data.npz').stat().st_size / 1e6:.0f} Mo) "
          f"en {time.time() - t0:.0f} s · aperçu : {out / 'apercu.png'}")


if __name__ == "__main__":
    main()
