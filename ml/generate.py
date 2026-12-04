"""
Génère un jeu d'images PPI étiquetées (présence d'un sous-marin) à partir de
scènes simulées aléatoires.

    python ml/generate.py data/ml/train --scenes 400 --images 8 --seed 0
    python ml/generate.py data/ml/val   --scenes 80  --images 8 --seed 1
    python ml/generate.py data/ml/test  --scenes 80  --images 8 --seed 2
    python ml/generate.py data/ml/test_novembre --scenes 80 --env bretagne_ibi_20261115.nc --seed 3

Chaque scène = un vrai ping (tracé de rayons) avec des paramètres tirés au
hasard ; on en tire plusieurs images (avec / sans sous-marin, fausses cibles,
bruit). Les jeux train / val / test viennent de graines différentes, donc de
scènes différentes : pas de fuite de données entre eux.

Sortie : <dossier>/data.npz (X, y, métadonnées) + meta.json + apercu.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.synth import N_BRG, N_RNG, R_IMG, Scene, make_images, sub_visibility  # noqa: E402
from sonar_tp.environment import load_netcdf_environment, synthetic_environment  # noqa: E402
from sonar_tp.ship import aspect_angle, offset, range_bearing  # noqa: E402
from sonar_tp.simulation import PingParams, run_ping, sonar_position  # noqa: E402


def load_envs(names):
    envs = []
    for n in names:
        if n.startswith("synth:"):
            envs.append((n, synthetic_environment(n.split(":", 1)[1])))
        else:
            envs.append((n, load_netcdf_environment(ROOT / "data" / n)))
    return envs


def random_scene(env, rng):
    """Tire une configuration plausible ; renvoie (ship, sub, params) ou None."""
    b = np.nan_to_num(env.bathy, nan=0.0)
    jj, ii = np.nonzero(b > 60)
    for _ in range(50):
        k = rng.integers(len(jj))
        lat, lon = float(env.lat[jj[k]]), float(env.lon[ii[k]])
        fond = env.bathy_at(lat, lon)
        dist = rng.uniform(1000.0, 6500.0)
        brg = rng.uniform(0, 360)
        la, lo = offset(lat, lon, dist, brg)
        if not env.is_sea(la, lo) or env.bathy_at(la, lo) < 30:
            continue
        ship = dict(lat=la, lon=lo, heading=float((brg + 180 + rng.normal(0, 40)) % 360))
        sub = dict(lat=lat, lon=lon, heading=float(rng.uniform(0, 360)),
                   depth=float(rng.uniform(20.0, max(25.0, min(350.0, fond - 15.0)))))
        towed = rng.random() < 0.5
        if towed:
            src = sonar_position(ship, 300.0)
            if not env.is_sea(src["lat"], src["lon"]):
                continue
            fond_src = env.bathy_at(src["lat"], src["lon"])
            z_src = float(min(rng.uniform(30.0, 250.0), max(fond_src - 20.0, 10.0)))
            p = PingParams(sonar="remorque", z_src=z_src, tow=300.0, f0=1500.0, pulse="LFM", Tp=1.0,
                           B=500.0, SL=220.0, bw_v=30.0, bruit=True, houle=bool(rng.random() < 0.5),
                           rmax_min=R_IMG + 500.0)
        else:
            p = PingParams(bruit=True, houle=bool(rng.random() < 0.5), rmax_min=R_IMG + 500.0)
        return ship, sub, p
    return None


def preview(X, labels, path, n=16):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = min(n, len(X))
    fig, axs = plt.subplots(2, k // 2, figsize=(2.2 * (k // 2), 5), facecolor="#0a1020")
    for ax, x, lab in zip(axs.ravel(), X[:k], labels[:k]):
        ax.imshow(np.asarray(x, dtype=float).T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1)
        t = ("SM" if lab["present"] else "—") + f" · {lab['n_false']} leurres"
        ax.set_title(t, color="#22d3ee" if lab["present"] else "#94a3b8", fontsize=8)
        if lab["present"] and lab["brg_bin"] >= 0:
            ax.plot(lab["brg_bin"], lab["rng_bin"], "o", mfc="none", mec="#fb7185", ms=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Relèvement (horizontal) × distance (vertical) · RSB local", color="w", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="dossier de sortie (ex. data/ml/train)")
    ap.add_argument("--scenes", type=int, default=400)
    ap.add_argument("--images", type=int, default=8, help="images par scène")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env", nargs="*", help="fichiers de data/ (défaut : tous les .nc ; synth:ete / synth:hiver possibles)")
    args = ap.parse_args()

    names = args.env or sorted(p.name for p in (ROOT / "data").glob("*.nc")) or ["synth:ete", "synth:hiver"]
    envs = load_envs(names)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X_all, rows = [], []
    rejected = 0
    t0 = time.time()
    for s in range(args.scenes):
        e_idx = int(rng.integers(len(envs)))
        name, env = envs[e_idx]
        # On garde les scènes où le sous-marin est physiquement atteignable et dans l'image :
        # un écho à -30 dB (zone d'ombre profonde) étiqueté « présent » ne ferait qu'ajouter du bruit d'étiquette.
        for _attempt in range(10):
            cfg = None
            while cfg is None:
                cfg = random_scene(env, rng)
            ship, sub, p = cfg
            src = sonar_position(ship, p.tow)
            dist, _ = range_bearing(src["lat"], src["lon"], sub["lat"], sub["lon"])
            _, brg_back = range_bearing(sub["lat"], sub["lon"], src["lat"], src["lon"])
            aspect = aspect_angle(sub["heading"], brg_back)
            res = run_ping(env, ship, sub, p, aspect)
            snr_phys, r_app = sub_visibility(res, res["raw"]["noise_mf"])
            if snr_phys >= 30.0 and r_app < R_IMG - 300.0:
                break
        rejected += _attempt
        scene = Scene(res, sub, rng)
        X, labels = make_images(scene, args.images, rng)
        X_all.append(X)
        for lab in labels:
            rows.append(dict(lab, scene=s, env=e_idx, sonar=int(p.sonar == "remorque"), z_src=p.z_src,
                             sub_depth=sub["depth"], dist=dist, aspect=aspect, se_db=res["budget"].get("SE", np.nan)))
        if (s + 1) % 20 == 0 or s == 0:
            el = time.time() - t0
            print(f"  scène {s + 1}/{args.scenes}  ({el:.0f} s écoulées, ~{el / (s + 1) * (args.scenes - s - 1):.0f} s restantes)")

    X = np.concatenate(X_all)
    cols = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(out / "data.npz", X=X, y=cols["present"].astype(np.int8),
                        **{k: v for k, v in cols.items() if k != "present"})
    meta = dict(envs=names, scenes=args.scenes, images_per_scene=args.images, seed=args.seed,
                scenes_rejetees=int(rejected),
                shape=[N_BRG, N_RNG], r_img_m=R_IMG, n=int(len(X)), positives=int(cols["present"].sum()),
                axes="X[n, relèvement, distance], valeurs = (RSB_dB + 5) / 40 bornées à [0, 1]")
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    preview(X, [dict(present=int(r["present"]), n_false=int(r["n_false"]), brg_bin=int(r["brg_bin"]),
                     rng_bin=int(r["rng_bin"])) for r in rows], out / "apercu.png")
    print(f"✔ {len(X)} images ({meta['positives']} avec sous-marin) -> {out / 'data.npz'} "
          f"({(out / 'data.npz').stat().st_size / 1e6:.1f} Mo) en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
