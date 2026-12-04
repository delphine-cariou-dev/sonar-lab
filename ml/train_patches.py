"""
Entraîne le CNN de vignettes (v2, 4 classes).

    python ml/train_patches.py data/ml2 --epochs 30

Attend <dossier>/train et <dossier>/val (ml/generate_patches.py).
Écrit <dossier>/runs/<nom>/ : best.pth, history.csv.
Sélection du meilleur modèle : AUC « sous-marin contre le reste » sur la validation.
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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.model_patch import PatchCNN  # noqa: E402
from ml.objects import SUB  # noqa: E402


def roc_auc(score, y):
    o = np.argsort(-np.asarray(score))
    y = np.asarray(y)[o]
    tpr = np.r_[0, np.cumsum(y) / max(y.sum(), 1)]
    fpr = np.r_[0, np.cumsum(1 - y) / max((1 - y).sum(), 1)]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


class Patches(Dataset):
    """Augmentation : miroir en relèvement (bâbord/tribord). Jamais en distance."""

    def __init__(self, folder, augment=False):
        d = np.load(Path(folder) / "data.npz")
        self.X, self.y = d["X"], d["y"].astype(np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].astype(np.float32)
        if self.augment and np.random.rand() < 0.5:
            x = x[::-1].copy()
        return torch.from_numpy(x)[None], int(self.y[i])


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return np.concatenate([torch.softmax(model(x.to(device)), 1).cpu().numpy() for x, _ in loader])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--name", default="cnn_vignettes")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(a.data)
    tr, va = Patches(root / "train", augment=True), Patches(root / "val")
    print(f"train : {len(tr)} vignettes · val : {len(va)} · {device}")
    tr_dl = DataLoader(tr, batch_size=a.batch, shuffle=True)
    va_dl = DataLoader(va, batch_size=512)
    model = PatchCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    out = root / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / "history.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["epoch", "train_loss", "val_loss", "val_acc", "val_auc_sm", "lr", "seconds"])
    best, wait = -1.0, 0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot = n = 0
        for x, y in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        p = predict(model, va_dl, device)
        yv = va.y
        val_loss = float(-np.mean(np.log(p[np.arange(len(yv)), yv] + 1e-7)))
        acc = float(np.mean(p.argmax(1) == yv))
        auc = roc_auc(p[:, SUB], yv == SUB)
        lr = opt.param_groups[0]["lr"]
        w.writerow([ep, f"{tot / n:.4f}", f"{val_loss:.4f}", f"{acc:.4f}", f"{auc:.4f}", f"{lr:.2e}",
                    f"{time.time() - t0:.1f}"])
        f.flush()
        flag = ""
        if auc > best:
            best, wait, flag = auc, 0, "  ← meilleur"
            torch.save(dict(state_dict=model.state_dict(), config=dict(model="PatchCNN", n_classes=4),
                            epoch=ep, val_auc=auc, val_acc=acc), out / "best.pth")
        else:
            wait += 1
        print(f"époque {ep:2d} · perte {tot / n:.3f} · val perte {val_loss:.3f} · précision {acc:.3f} · "
              f"AUC sous-marin {auc:.3f} · lr {lr:.1e}{flag}")
        if wait >= a.patience:
            print(f"Arrêt anticipé : pas de progrès depuis {a.patience} époques.")
            break
    f.close()
    (out / "train_args.json").write_text(json.dumps(vars(a), indent=2), encoding="utf-8")
    print(f"✔ meilleure AUC sous-marin (val) = {best:.3f} -> {out / 'best.pth'}")


if __name__ == "__main__":
    main()
