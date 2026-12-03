"""
Aperçu rapide d'un fichier d'environnement (Copernicus ou synthétique) :
cartes de bathymétrie, T et S de surface, Hs, célérité à une profondeur
donnée, et profils T/S/c en deux points (plateau et large).

    python scripts/apercu_donnees.py data/bretagne_ibi_20261201.nc
    python scripts/apercu_donnees.py --synthetique ete
    python scripts/apercu_donnees.py data/xxx.nc --point 48.0 -5.5 --prof 50
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonar_tp.environment import load_netcdf_environment, synthetic_environment  # noqa: E402
from sonar_tp.physics import sound_speed_mackenzie  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fichier", nargs="?")
    ap.add_argument("--synthetique", choices=["ete", "hiver"])
    ap.add_argument("--point", nargs=2, type=float, metavar=("LAT", "LON"),
                    help="point pour le profil 'plateau' (défaut : choisi automatiquement)")
    ap.add_argument("--prof", type=float, default=100.0, help="profondeur de la carte de célérité (m)")
    args = ap.parse_args()

    if args.fichier:
        env = load_netcdf_environment(args.fichier)
        png = Path(args.fichier).with_suffix(".png")
    else:
        env = synthetic_environment(args.synthetique or "ete")
        png = Path(f"data/apercu_synthetique_{args.synthetique or 'ete'}.png")

    lon, lat = env.lon, env.lat
    ext = [lon[0], lon[-1], lat[0], lat[-1]]
    aspect = 1 / np.cos(np.radians(lat.mean()))

    # Points de profil : un sur le plateau (~100 m) et le plus profond
    b = np.where(np.isnan(env.bathy), -1, env.bathy)
    if args.point:
        p1 = tuple(args.point)
    else:
        j, i = np.unravel_index(np.argmin(np.abs(b - 110)), b.shape)
        p1 = (lat[j], lon[i])
    j, i = np.unravel_index(np.argmax(b), b.shape)
    p2 = (lat[j], lon[i])

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 4)
    cartes = [
        ("Bathymétrie (m)", env.layer("bathy"), "Blues", None),
        ("Température de surface (°C)", env.layer("T", 0), "inferno", None),
        ("Salinité de surface (psu)", env.layer("S", 0), "viridis", None),
        ("Hs (m)", env.layer("hs"), "magma", None),
        (f"Célérité à {args.prof:.0f} m (m/s)", env.layer("c", args.prof), "cividis", None),
    ]
    pos = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]
    for (titre, champ, cmap, _), (r, c) in zip(cartes, pos):
        ax = fig.add_subplot(gs[r, c])
        im = ax.imshow(champ, origin="lower", extent=ext, cmap=cmap, aspect=aspect)
        if "Bathy" in titre:
            ax.contour(lon, lat, env.bathy, levels=[100, 200, 1000, 2000, 4000],
                       colors="w", linewidths=0.5, alpha=0.6)
        for (la, lo), m in ((p1, "o"), (p2, "s")):
            ax.plot(lo, la, m, color="cyan", mec="k", ms=7)
        ax.set_title(titre, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)

    # Profils
    axT = fig.add_subplot(gs[1, 1])
    axS = fig.add_subplot(gs[1, 2], sharey=axT)
    axC = fig.add_subplot(gs[1, 3], sharey=axT)
    for (la, lo), nom, col in ((p1, "plateau", "#22d3ee"), (p2, "large", "#fbbf24")):
        z, T, S = env.profile_at(la, lo)
        zb = env.bathy_at(la, lo)
        m = z <= zb
        c = sound_speed_mackenzie(T, S, z)
        lab = f"{nom} ({la:.2f}N, {lo:.2f}E, fond {zb:.0f} m)"
        axT.plot(T[m], z[m], color=col, label=lab)
        axS.plot(S[m], z[m], color=col)
        axC.plot(c[m], z[m], color=col)
        k = np.argmin(np.where(m, c, np.inf))
        axC.plot(c[k], z[k], "x", color=col)
    axT.set_yscale("symlog", linthresh=200)
    axT.set_ylim(np.nanmax(env.bathy) * 1.02, 0)
    axT.set_ylabel("Profondeur (m)")
    axT.set_xlabel("T (°C)"); axS.set_xlabel("S (psu)"); axC.set_xlabel("c (m/s)  ×: minimum")
    axT.legend(fontsize=7, loc="lower right")
    for ax in (axT, axS, axC):
        ax.grid(alpha=0.2)

    fig.suptitle(f"{env.name} — {env.description}", fontsize=12)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=110)
    print(f"✔ Image : {png}")
    plt.show()


if __name__ == "__main__":
    main()
