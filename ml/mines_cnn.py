"""
Classifieur de chasse aux mines : CNN sur la vignette « reflet + ombre » + les 6 mesures de la chaîne
classique (fusion tardive). Sortie : probabilité que la détection soit une mine.

    python ml/mines_cnn.py data/mines --epochs 25

Attend <dossier>/{train,val,test}/data.npz (ml/mines_generate.py).
Écrit <dossier>/runs/cnn/ : best.pth (meilleure AUC de validation), history.csv, eval_test.json.
L'évaluation sur le test compare le CNN aux règles à taux de fausses alarmes égal, par type de fond.
L'appli charge automatiquement data/mines/runs/cnn/best.pth s'il existe.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEABEDS = ("sable", "rides", "roches")


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2))


class MineCNN(nn.Module):
    """Vignette [B, 1, 64, 96] -> 3 blocs conv (64×96 -> 8×12) -> max + moyenne globales (192)
    concaténées aux 6 mesures passées dans un petit MLP (32) -> probabilité « mine » (logit)."""

    def __init__(self, n_feat=6, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(block(1, 24), block(24, 48), block(48, 96))
        self.mlp = nn.Sequential(nn.Linear(n_feat, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * 96 + 32, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, f):
        g = self.conv(x)
        g = torch.cat([g.amax(dim=(2, 3)), g.mean(dim=(2, 3)), self.mlp(f)], 1)
        return self.head(g)[:, 0]


def load(folder):
    d = np.load(Path(folder) / "data.npz")
    return {k: d[k] for k in d.files}


def tensors(d):
    """Vignettes gardées en int8 (×127) en mémoire, converties en float lot par lot (voir as_float)."""
    return torch.from_numpy(d["X"])[:, None], torch.from_numpy(d["F"].astype(np.float32))


def as_float(x):
    return x.float() / 127 if x.dtype == torch.int8 else x


@torch.no_grad()
def predict(model, X, F, device, batch=512):
    model.eval()
    out = [torch.sigmoid(model(as_float(X[i:i + batch]).to(device), F[i:i + batch].to(device))).cpu()
           for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def roc_auc(score, y):
    o = np.argsort(-score)
    y = y[o]
    tpr = np.r_[0, np.cumsum(y) / max(y.sum(), 1)]
    fpr = np.r_[0, np.cumsum(1 - y) / max((1 - y).sum(), 1)]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def evaluate(p, d):
    """Par détection (une passe) : AUC ; le CNN au seuil 0,5 ; les règles ; et le CNN réglé pour faire
    exactement autant de fausses alarmes que les règles (comparaison à taux de FA égal)."""
    y, rule = d["y"], d["rule"]
    res = {}
    for name, m in [("tous", np.ones_like(y, bool))] + [(s, d["seabed"] == i) for i, s in enumerate(SEABEDS)]:
        yy, pp, rr = y[m], p[m], rule[m]
        neg = max(int((1 - yy).sum()), 1)
        n_fa_rule = int(((rr == 1) & (yy == 0)).sum())
        thr = np.sort(pp[yy == 0])[::-1][n_fa_rule] if n_fa_rule < neg else 0.0   # même nombre de FA
        res[name] = dict(n=int(m.sum()), mines=int(yy.sum()), auc=round(roc_auc(pp, yy), 3),
                         regles_pd=round(float(rr[yy == 1].mean()), 3), regles_fa=n_fa_rule,
                         cnn_pd_meme_fa=round(float((pp[yy == 1] > thr).mean()), 3),
                         cnn05_pd=round(float((pp[yy == 1] >= 0.5).mean()), 3),
                         cnn05_fa=int(((pp >= 0.5) & (yy == 0)).sum()),
                         cnn05_fa_rochers=int(((pp >= 0.5) & (d["kind"][m] == 1)).sum()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--name", default="cnn")
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = load(Path(a.data) / "train"), load(Path(a.data) / "val")
    Xtr, Ftr = tensors(tr)
    ytr = torch.from_numpy(tr["y"].astype(np.float32))
    Xva, Fva = tensors(va)
    out = Path(a.data) / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    model = MineCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    pos_w = torch.tensor((1 - tr["y"]).sum() / max(tr["y"].sum(), 1), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)               # classes déséquilibrées : poids sur « mine »
    print(f"{len(ytr)} vignettes d'entraînement ({int(ytr.sum())} mines), {len(va['y'])} de validation, {device}")
    best, hist = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t, tot, n = time.time(), 0.0, 0
        perm = torch.randperm(len(ytr))
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            x, fd, yb = as_float(Xtr[idx]), Ftr[idx], ytr[idx]
            if np.random.rand() < 0.5:                             # miroir le long de la route : physiquement
                x = x.flip(2)                                      # valide (jamais en distance : ombre derrière)
            x = x + 0.05 * torch.randn_like(x)                     # un peu de bruit
            loss = loss_fn(model(x.to(device), fd.to(device)), yb.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
            n += len(idx)
        sched.step()
        auc = roc_auc(predict(model, Xva, Fva, device), va["y"])
        hist.append(dict(epoch=ep, train_loss=round(tot / n, 4), val_auc=round(auc, 4)))
        flag = ""
        if auc > best:
            best = auc
            torch.save(dict(state_dict=model.state_dict(), config=dict(model="MineCNN", n_feat=6), epoch=ep,
                            val_auc=auc), out / "best.pth")
            flag = "  ← meilleur"
        print(f"époque {ep:2d}  perte {tot / n:.4f}  AUC val {auc:.4f}  ({time.time() - t:.0f} s){flag}")
    with open(out / "history.csv", "w", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)
    te = load(Path(a.data) / "test")
    model.load_state_dict(torch.load(out / "best.pth", map_location=device)["state_dict"])
    Xte, Fte = tensors(te)
    res = evaluate(predict(model, Xte, Fte, device), te)
    (out / "eval_test.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nTest (par détection, une passe) :")
    print(f"{'fond':8s} {'AUC':>6s} {'règles Pd':>10s} {'règles FA':>10s} {'CNN Pd (même FA)':>17s} "
          f"{'CNN Pd@0,5':>11s} {'CNN FA@0,5':>11s}")
    for k, r in res.items():
        print(f"{k:8s} {r['auc']:6.3f} {r['regles_pd']:10.2f} {r['regles_fa']:10d} {r['cnn_pd_meme_fa']:17.2f} "
              f"{r['cnn05_pd']:11.2f} {r['cnn05_fa']:11d}")


def load_classifier(path):
    """Pour l'appli : renvoie clf(vignettes [N,64,96], mesures [N,6]) -> probabilités [N]."""
    ck = torch.load(path, map_location="cpu")
    model = MineCNN(n_feat=ck["config"].get("n_feat", 6))
    model.load_state_dict(ck["state_dict"])
    model.eval()

    @torch.no_grad()
    def clf(X, F):
        return torch.sigmoid(model(torch.from_numpy(np.asarray(X, np.float32))[:, None],
                                   torch.from_numpy(np.asarray(F, np.float32)))).numpy()
    return clf


if __name__ == "__main__":
    main()
