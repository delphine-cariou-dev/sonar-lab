"""
Entraîne le CNN « sous-marin présent ? » sur les images PPI.

    python ml/train.py data/ml --epochs 25

Attend <dossier>/train et <dossier>/val (créés par ml/generate.py).
Écrit dans <dossier>/runs/<nom>/ : best.pth (poids + config), history.csv.

Critère de sélection du meilleur modèle : AUC sur la validation (indépendante
du seuil de décision, et c'est la métrique qu'on compare au CFAR).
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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.dataset import PPIDataset  # noqa: E402
from ml.model import SonarCNN  # noqa: E402


def roc_auc(score, y):
    """AUC de la courbe ROC (sans dépendance externe)."""
    o = np.argsort(-np.asarray(score))
    y = np.asarray(y)[o]
    tpr = np.r_[0, np.cumsum(y) / max(y.sum(), 1)]
    fpr = np.r_[0, np.cumsum(1 - y) / max((1 - y).sum(), 1)]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for x, _ in loader:
        out.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="dossier contenant train/ et val/ (ex. data/ml)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6, help="arrêt anticipé si l'AUC val ne progresse plus")
    ap.add_argument("--name", default="cnn")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(args.data)
    train_ds, val_ds = PPIDataset(root / "train", augment=True), PPIDataset(root / "val")
    print(f"train : {len(train_ds)} images ({int(train_ds.y.sum())} avec SM) · val : {len(val_ds)} · {device}")
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    model = SonarCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    out = root / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    hist_f = open(out / "history.csv", "w", newline="")
    hist = csv.writer(hist_f)
    hist.writerow(["epoch", "train_loss", "val_loss", "val_auc", "val_acc", "lr", "seconds"])

    best, wait = -1.0, 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        p = predict(model, val_dl, device)
        yv = val_ds.y
        val_loss = float(-np.mean(yv * np.log(p + 1e-7) + (1 - yv) * np.log(1 - p + 1e-7)))
        auc = roc_auc(p, yv)
        acc = float(np.mean((p > 0.5) == (yv > 0.5)))
        sched.step(auc)
        lr = opt.param_groups[0]["lr"]
        hist.writerow([ep, f"{tot / n:.4f}", f"{val_loss:.4f}", f"{auc:.4f}", f"{acc:.4f}", lr, f"{time.time() - t0:.1f}"])
        hist_f.flush()
        flag = ""
        if auc > best:
            best, wait, flag = auc, 0, "  ← meilleur"
            torch.save(dict(state_dict=model.state_dict(), config=dict(model="SonarCNN"), epoch=ep,
                            val_auc=auc), out / "best.pth")
        else:
            wait += 1
        print(f"époque {ep:2d} · perte {tot / n:.4f} · val perte {val_loss:.4f} · AUC {auc:.3f} · "
              f"précision {acc:.3f} · lr {lr:.1e}{flag}")
        if wait >= args.patience:
            print(f"Arrêt anticipé : pas de progrès depuis {args.patience} époques.")
            break
    hist_f.close()
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(f"✔ meilleur AUC val = {best:.3f} -> {out / 'best.pth'}")


if __name__ == "__main__":
    main()
