"""
Évalue le CNN sur un jeu de test et le compare à la référence classique (CFAR).

    python ml/evaluate.py data/ml/test data/ml/runs/cnn/best.pth
    python ml/evaluate.py data/ml/test_novembre data/ml/runs/cnn/best.pth

Référence CFAR : l'image est déjà normalisée par le bruit local (RSB en dB) ;
le détecteur classique déclare « sous-marin » si un pixel dépasse un seuil.
Son score est donc le maximum de l'image. Les deux détecteurs sont comparés
à TAUX DE FAUSSE ALARME ÉGAL (courbes ROC), et en probabilité de détection en
fonction du RSB du sous-marin.

Sorties (dans le dossier du modèle) : eval_<jeu>.json, roc_<jeu>.png, pd_rsb_<jeu>.png
Le modèle est optionnel : sans lui, seule la référence CFAR est évaluée.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def roc(score, y):
    o = np.argsort(-np.asarray(score, dtype=float))
    ys = np.asarray(y)[o]
    tpr = np.r_[0, np.cumsum(ys) / max(ys.sum(), 1)]
    fpr = np.r_[0, np.cumsum(1 - ys) / max((1 - ys).sum(), 1)]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    return fpr, tpr, auc


def threshold_at_pfa(score, y, pfa):
    """Seuil donnant un taux de fausse alarme ≈ pfa sur les images SANS sous-marin."""
    neg = np.sort(np.asarray(score)[np.asarray(y) == 0])[::-1]
    k = max(int(np.floor(pfa * len(neg))), 0)
    return neg[min(k, len(neg) - 1)]


def pd_at_pfa(score, y, pfa):
    t = threshold_at_pfa(score, y, pfa)
    pos = np.asarray(score)[np.asarray(y) == 1]
    return float(np.mean(pos > t)), float(t)


def cfar_score(X):
    return X.reshape(len(X), -1).astype(np.float32).max(axis=1)


def cnn_score(X, ckpt):
    import torch
    from ml.model import SonarCNN
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SonarCNN().to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            x = torch.from_numpy(X[i:i + 256].astype(np.float32))[:, None].to(device)
            out.append(torch.sigmoid(model(x)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", help="dossier du jeu de test (contient data.npz)")
    ap.add_argument("ckpt", nargs="?", help="best.pth (optionnel)")
    args = ap.parse_args()

    d = np.load(Path(args.test) / "data.npz")
    X, y = d["X"], d["y"].astype(int)
    snr = d["snr_peak_db"]
    n_false = d["n_false"]
    name = Path(args.test).name
    out_dir = Path(args.ckpt).parent if args.ckpt else Path(args.test)

    scores = {"CFAR (max de l'image)": cfar_score(X)}
    if args.ckpt:
        scores["CNN"] = cnn_score(X, args.ckpt)

    res = dict(jeu=name, n=int(len(y)), positifs=int(y.sum()), detecteurs={})
    for k, s in scores.items():
        _, _, auc = roc(s, y)
        r = dict(auc=auc)
        for pfa in (0.1, 0.05, 0.01):
            pd, thr = pd_at_pfa(s, y, pfa)
            r[f"pd_a_pfa_{pfa}"] = pd
            r[f"seuil_a_pfa_{pfa}"] = float(thr)
        # robustesse aux leurres : AUC sur les images sans / avec leurres
        for lab, m in (("sans_leurre", n_false == 0), ("avec_leurres", n_false > 0)):
            if (y[m] == 1).any() and (y[m] == 0).any():
                r[f"auc_{lab}"] = roc(s[m], y[m])[2]
        res["detecteurs"][k] = r
        print(f"{k:24s} AUC {auc:.3f} · Pd à Pfa 5 % : {r['pd_a_pfa_0.05']:.2f} · "
              f"Pd à Pfa 1 % : {r['pd_a_pfa_0.01']:.2f}"
              + (f" · AUC sans/avec leurres : {r.get('auc_sans_leurre', np.nan):.2f} / "
                 f"{r.get('auc_avec_leurres', np.nan):.2f}"))

    # Probabilité de détection en fonction du RSB (seuil fixé à Pfa = 5 %)
    bins = np.arange(8, 32, 3)
    pos = y == 1
    curves = {}
    for k, s in scores.items():
        t = threshold_at_pfa(s, y, 0.05)
        pd = []
        for a, b in zip(bins[:-1], bins[1:]):
            m = pos & (snr >= a) & (snr < b)
            pd.append(float(np.mean(s[m] > t)) if m.any() else np.nan)
        curves[k] = pd
    res["pd_vs_rsb"] = dict(bins_db=bins.tolist(), courbes=curves, pfa=0.05)

    (out_dir / f"eval_{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"CFAR (max de l'image)": "#94a3b8", "CNN": "#22d3ee"}
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for k, s in scores.items():
        f, t, auc = roc(s, y)
        ax.plot(f, t, color=cols.get(k), lw=2, label=f"{k} · AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], ":", color="#64748b")
    ax.set_xlabel("Taux de fausse alarme (Pfa)"); ax.set_ylabel("Probabilité de détection (Pd)")
    ax.set_title(f"Courbes ROC · {name}"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_dir / f"roc_{name}.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    c = (bins[:-1] + bins[1:]) / 2
    for k, pd in curves.items():
        ax.plot(c, pd, "o-", color=cols.get(k), lw=2, label=k)
    ax.set_xlabel("RSB du sous-marin après filtre adapté (dB)"); ax.set_ylabel("Pd à Pfa = 5 %")
    ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(); ax.set_title(f"Détection selon le RSB · {name}")
    fig.tight_layout(); fig.savefig(out_dir / f"pd_rsb_{name}.png", dpi=110); plt.close(fig)
    print(f"✔ résultats -> {out_dir}/eval_{name}.json, roc_{name}.png, pd_rsb_{name}.png")


if __name__ == "__main__":
    main()
