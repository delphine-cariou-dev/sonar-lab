"""
Évalue un ou plusieurs classifieurs de vignettes et les compare à la référence par
caractéristiques expertes (régression logistique, ml/features.py).

    python ml/evaluate_patches.py data/ml3/test data/ml3/runs              # tous les modèles de runs/
    python ml/evaluate_patches.py data/ml3/test data/ml3/runs/ppi+sas+depth/best.pth
    python ml/evaluate_patches.py data/ml3/test                            # référence seule

Avec plusieurs modèles (par exemple ppi, ppi+sas, ppi+sas+depth), on obtient l'étude d'ablation :
ce que chaque source d'information apporte.

La référence est apprise sur <test>/../train. Mesures :
  * matrice de confusion 4 classes (CNN) ;
  * « sous-marin contre le reste » : ROC, AUC, Pd à Pfa 5 % et 1 % (CNN et référence) ;
  * d'où viennent les fausses alarmes (bruit, épaves, bancs) ;
  * Pd selon le RSB, séparément pour les impulsions CW et LFM.
Sorties dans le dossier du modèle (ou du test) : eval_vignettes_<jeu>.json + 3 figures.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.features import Logistic, extract  # noqa: E402
from ml.objects import CLASSES, SUB  # noqa: E402
from ml.patches import PULSES  # noqa: E402


def roc(score, y):
    o = np.argsort(-np.asarray(score, dtype=float))
    ys = np.asarray(y)[o].astype(float)
    tpr = np.r_[0, np.cumsum(ys) / max(ys.sum(), 1)]
    fpr = np.r_[0, np.cumsum(1 - ys) / max((1 - ys).sum(), 1)]
    return fpr, tpr, float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def thr_at_pfa(score, is_pos, pfa):
    neg = np.sort(np.asarray(score)[~is_pos])[::-1]
    return float(neg[min(int(np.floor(pfa * len(neg))), len(neg) - 1)])


def cnn_probs(d, ckpt):
    import torch
    from ml.model_patch import build_model, model_inputs
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st = torch.load(ckpt, map_location=device)
    m = build_model(st.get("config", {})).to(device)
    m.load_state_dict(st["state_dict"])
    m.eval()
    X = d["X"]
    S = d["S"] if "S" in d.files else np.zeros((len(X), 1, 1), np.float16)
    F = d["F"] if "F" in d.files else np.zeros((len(X), 3), np.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            t = [torch.from_numpy(a[i:i + 512].astype(np.float32)).to(device) for a in (X, S, F)]
            out.append(torch.softmax(m(**model_inputs(m, t[0][:, None], t[1][:, None], t[2])), 1).cpu().numpy())
    return np.concatenate(out)


def list_ckpts(args):
    out = []
    for a in args:
        p = Path(a)
        out += sorted(p.glob("*/best.pth")) if p.is_dir() else [p]
    return out


def summarize(s, y, pulse):
    is_sub = y == SUB
    _, _, auc = roc(s, is_sub)
    r = dict(auc_sous_marin=auc)
    t5 = thr_at_pfa(s, is_sub, 0.05)
    for pfa in (0.05, 0.01):
        t = thr_at_pfa(s, is_sub, pfa)
        r[f"pd_a_pfa_{pfa}"] = float(np.mean(s[is_sub] > t))
        r[f"seuil_a_pfa_{pfa}"] = t
    # d'où viennent les fausses alarmes, au seuil Pfa 5 %
    r["fausses_alarmes_pfa_5"] = {CLASSES[c]: float(np.mean(s[y == c] > t5)) for c in range(4) if c != SUB}
    r["auc_par_impulsion"] = {}
    for p, info in PULSES.items():
        m = pulse == p
        if is_sub[m].any() and (~is_sub[m]).any():
            r["auc_par_impulsion"][info["nom"]] = roc(s[m], is_sub[m])[2]
    return r


def confusion(y, probs):
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(y, probs.argmax(1)):
        cm[t, p] += 1
    return cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test")
    ap.add_argument("ckpts", nargs="*", help="checkpoints best.pth, ou un dossier runs/ (tous ses modèles)")
    a = ap.parse_args()
    test = Path(a.test)
    d = np.load(test / "data.npz")
    X, y, snr, pulse = d["X"], d["y"].astype(int), d["snr"], d["pulse"].astype(int)
    has_depth = "F" in d.files
    is_sub = y == SUB
    name = test.name
    ckpts = list_ckpts(a.ckpts)
    out_dir = (ckpts[0].parent if len(ckpts) == 1 else Path(a.ckpts[0]) if Path(a.ckpts[0]).is_dir()
               else ckpts[0].parent.parent) if ckpts else test

    # Références : caractéristiques expertes + régression logistique, apprises sur le jeu d'entraînement
    tr = np.load(test.parent / "train" / "data.npz")
    n_fit = min(len(tr["y"]), 12000)
    print(f"Référence : extraction des caractéristiques ({n_fit} vignettes d'entraînement)…")
    Ftr, Fte = extract(tr["X"][:n_fit]), extract(X)
    ytr = (tr["y"][:n_fit] == SUB).astype(float)
    scores = {"Caractéristiques expertes": Logistic().fit(Ftr, ytr).predict(Fte)}
    if has_depth and "F" in tr.files:
        scores["Experts + profondeur"] = Logistic().fit(np.hstack([Ftr, tr["F"][:n_fit]]), ytr).predict(
            np.hstack([Fte, d["F"]]))
    cnn = {}
    for ck in ckpts:
        label = f"CNN {ck.parent.name}"
        probs = cnn_probs(d, ck)
        cnn[label] = (ck, probs)
        scores[label] = probs[:, SUB]

    res = dict(jeu=name, n=int(len(y)), detecteurs={})
    for k, sc in scores.items():
        r = summarize(sc, y, pulse)
        res["detecteurs"][k] = r
        print(f"{k:28s} AUC {r['auc_sous_marin']:.3f} · Pd à Pfa 5 % : {r['pd_a_pfa_0.05']:.2f} · Pd à Pfa 1 % : "
              f"{r['pd_a_pfa_0.01']:.2f} · AUC par impulsion : "
              + ", ".join(f"{n.split(' ')[1]} {v:.2f}" for n, v in r["auc_par_impulsion"].items()))
    for label, (ck, probs) in cnn.items():
        cm = confusion(y, probs)
        print(f"\nMatrice de confusion · {label} (lignes = vérité, colonnes = prédiction) :")
        print("            " + " ".join(f"{c[:9]:>10s}" for c in CLASSES))
        for i, c in enumerate(CLASSES):
            print(f"{c[:10]:>10s}  " + " ".join(f"{v:10d}" for v in cm[i]))
        print(f"Précision globale : {np.trace(cm) / cm.sum():.3f}")
        # résultats propres à ce modèle, dans son dossier : l'appli y lit le seuil à Pfa 5 %
        own = dict(jeu=name, n=int(len(y)), detecteurs={"CNN": res["detecteurs"][label],
                   "Caractéristiques expertes": res["detecteurs"]["Caractéristiques expertes"]},
                   confusion=dict(classes=CLASSES, lignes_vraies_colonnes_predites=cm.tolist(),
                                  precision_globale=float(np.trace(cm) / cm.sum())))
        (ck.parent / f"eval_vignettes_{name}.json").write_text(json.dumps(own, indent=2, ensure_ascii=False),
                                                                 encoding="utf-8")

    # Pd selon le RSB, CW contre LFM (seuil Pfa 5 % calculé sur tout le jeu)
    bins = np.arange(14, 58, 4)
    res["pd_vs_rsb"] = dict(bins_db=bins.tolist(), courbes={})
    for k, sc in scores.items():
        t = thr_at_pfa(sc, is_sub, 0.05)
        for lab, sel in (("CW", pulse == 0), ("LFM", pulse > 0)):
            pd = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = is_sub & sel & (snr >= lo) & (snr < hi)
                pd.append(float(np.mean(sc[m] > t)) if m.any() else None)
            res["pd_vs_rsb"]["courbes"][f"{k} · {lab}"] = pd
    (out_dir / f"eval_comparaison_{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    palette = ["#94a3b8", "#64748b", "#22d3ee", "#a78bfa", "#f59e0b", "#34d399", "#f472b6"]
    col = {k: palette[i % len(palette)] for i, k in enumerate(scores)}
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for k, sc in scores.items():
        fpr, tpr, auc = roc(sc, is_sub)
        ax.plot(fpr, tpr, color=col[k], lw=2, ls="--" if not k.startswith("CNN") else "-", label=f"{k} · AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], ":", color="#64748b")
    ax.set_xlabel("Pfa (leurres et bruit pris pour un sous-marin)"); ax.set_ylabel("Pd (sous-marins reconnus)")
    ax.set_title(f"Sous-marin contre le reste · {name}"); ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_dir / f"roc_vignettes_{name}.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    c = (bins[:-1] + bins[1:]) / 2
    for k, pd in res["pd_vs_rsb"]["courbes"].items():
        det = k.split(" · ")[0]
        ax.plot(c, [np.nan if v is None else v for v in pd], "o-" if k.endswith("LFM") else "s--",
                color=col[det], lw=2, label=k)
    ax.set_xlabel("RSB du sous-marin (dB)"); ax.set_ylabel("Pd à Pfa = 5 %"); ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3); ax.legend(fontsize=7); ax.set_title(f"Reconnaissance selon le RSB · {name}")
    fig.tight_layout(); fig.savefig(out_dir / f"pd_rsb_vignettes_{name}.png", dpi=110); plt.close(fig)

    for label, (ck, probs) in cnn.items():
        cm = confusion(y, probs)
        cmn = cm / cm.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(5, 4.4))
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="w" if cmn[i, j] > 0.5 else "k")
        ax.set_xticks(range(4), CLASSES, rotation=20); ax.set_yticks(range(4), CLASSES)
        ax.set_xlabel("prédiction"); ax.set_ylabel("vérité"); ax.set_title(f"Matrice de confusion · {label}")
        fig.tight_layout(); fig.savefig(ck.parent / f"confusion_vignettes_{name}.png", dpi=110); plt.close(fig)
    print(f"✔ résultats -> {out_dir}")


if __name__ == "__main__":
    main()
