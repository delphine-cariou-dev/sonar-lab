"""
Aperçu d'un jeu de données PPI, en écran ROND (même représentation que l'interface).

    python ml/apercu.py data/ml/train
    python ml/apercu.py data/ml/test --n 12

Écrit <dossier>/apercu.png : chaque vignette est un écran sonar, frégate au
centre, nord en haut, cercles tous les 2 km. Cercle rose : le sous-marin (s'il
est présent). Couleur : RSB local (dB au-dessus du bruit).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.synth import DB_MAX, DB_MIN  # noqa: E402
from ml.viz import bins_to_xy_km, to_disk  # noqa: E402

SONAR_GREEN = ["#000a04", "#022b14", "#0a8a3c", "#8dfc5e", "#fffbd1"]


def draw(X, y, brg_bin, rng_bin, n_false, path, n=16, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("sonar", SONAR_GREEN)
    rng = np.random.default_rng(seed)
    pos, neg = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    idx = np.r_[rng.choice(pos, min(n // 2, len(pos)), replace=False),
                rng.choice(neg, min(n // 2, len(neg)), replace=False)]
    cols = 8 if len(idx) > 8 else len(idx)
    rows = int(np.ceil(len(idx) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.5 * rows), facecolor="#0a1020")
    t = np.linspace(0, 2 * np.pi, 100)
    for ax, i in zip(np.ravel(axs), idx):
        db = np.asarray(X[i], dtype=float) * (DB_MAX - DB_MIN) + DB_MIN
        ax.imshow(to_disk(db), origin="lower", extent=[-8, 8, -8, 8], cmap=cmap, vmin=-3, vmax=22)
        for k in (2, 4, 6, 8):
            ax.plot(k * np.sin(t), k * np.cos(t), color="#8dfc5e", lw=0.4, alpha=0.35)
        ax.plot(0, 0, "^", color="#fbbf24", ms=5)
        if y[i] == 1 and brg_bin[i] >= 0:
            x0, y0 = bins_to_xy_km(brg_bin[i], rng_bin[i])
            ax.plot(x0, y0, "o", mfc="none", mec="#fb7185", ms=13, mew=1.5)
        ax.set_title(("SOUS-MARIN" if y[i] else "pas de sous-marin") + f" · {n_false[i]} leurre(s)",
                     color="#22d3ee" if y[i] else "#94a3b8", fontsize=8)
        ax.set_xlim(-8.3, 8.3); ax.set_ylim(-8.3, 8.3); ax.axis("off")
    for ax in np.ravel(axs)[len(idx):]:
        ax.axis("off")
    fig.suptitle("Écrans sonar du jeu de données · frégate au centre, nord en haut, cercles tous les 2 km · "
                 "cercle rose = sous-marin", color="w", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dossier")
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()
    d = np.load(Path(a.dossier) / "data.npz")
    draw(d["X"], d["y"], d["brg_bin"], d["rng_bin"], d["n_false"], Path(a.dossier) / "apercu.png", n=a.n)
    print(f"✔ {Path(a.dossier) / 'apercu.png'}")


if __name__ == "__main__":
    main()
