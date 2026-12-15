"""
Entraîne le classifieur de vignettes (4 classes).

    python ml/train_patches.py data/ml3 --epochs 30                         # PPI + SAS (modèle de l'appli)
    python ml/train_patches.py data/ml3 --inputs ppi --epochs 30            # PPI seul (comme la v2)
    python ml/train_patches.py data/ml3 --inputs ppi,sas,depth --epochs 30  # + profondeur (ablation)

La profondeur est toujours calculée et enregistrée (F) par ml/generate_patches.py, mais elle n'entre plus
dans le modèle par défaut : l'ablation a montré qu'elle n'apporte rien quand l'image SAS est là.

--inputs choisit les entrées : ppi (vignette PPI), sas (vignette SAS), depth (profondeur estimée,
fond, hauteur au-dessus du fond). Comparer les trois modèles = étude d'ablation.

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
from ml.model_patch import FusionCNN, model_inputs  # noqa: E402
from ml.objects import SUB  # noqa: E402


def roc_auc(score, y):
    o = np.argsort(-np.asarray(score))
    y = np.asarray(y)[o]
    tpr = np.r_[0, np.cumsum(y) / max(y.sum(), 1)]
    fpr = np.r_[0, np.cumsum(1 - y) / max((1 - y).sum(), 1)]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


class Patches(Dataset):
    """Vignettes PPI (X), SAS (S) et profondeur (F). Augmentation : miroir bâbord/tribord
    (relèvement du PPI et travers du SAS ensemble). Jamais en distance."""

    def __init__(self, folder, augment=False):
        d = np.load(Path(folder) / "data.npz")
        self.X, self.y = d["X"], d["y"].astype(np.int64)
        self.S = d["S"] if "S" in d.files else None
        self.F = d["F"] if "F" in d.files else None
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].astype(np.float32)
        s = self.S[i].astype(np.float32) if self.S is not None else np.zeros((1, 1), np.float32)
        f = self.F[i].astype(np.float32) if self.F is not None else np.zeros(3, np.float32)
        if self.augment and np.random.rand() < 0.5:
            x = x[::-1].copy()
            if self.S is not None:
                s = s[:, ::-1].copy()
        return torch.from_numpy(x)[None], torch.from_numpy(s)[None], torch.from_numpy(f), int(self.y[i])


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for x, s, fd, _ in loader:
        out.append(torch.softmax(model(**model_inputs(model, x.to(device), s.to(device), fd.to(device))), 1)
                   .cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--inputs", default="ppi,sas", help="entrées parmi ppi, sas, depth (séparées par des virgules)")
    ap.add_argument("--name", default=None, help="nom du dossier de sortie (défaut : d'après les entrées)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(a.data)
    tr, va = Patches(root / "train", augment=True), Patches(root / "val")
    inputs = tuple(k.strip() for k in a.inputs.split(",") if k.strip())
    if ("sas" in inputs and tr.S is None) or ("depth" in inputs and tr.F is None):
        raise SystemExit("Ce jeu de données n'a pas les entrées SAS/profondeur : régénérez-le avec "
                         "ml/generate_patches.py, ou utilisez --inputs ppi.")
    name = a.name or "+".join(inputs)
    print(f"train : {len(tr)} vignettes · val : {len(va)} · entrées : {', '.join(inputs)} · {device}")
    tr_dl = DataLoader(tr, batch_size=a.batch, shuffle=True)
    va_dl = DataLoader(va, batch_size=512)
    model = FusionCNN(inputs=inputs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    out = root / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / "history.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["epoch", "train_loss", "val_loss", "val_acc", "val_auc_sm", "lr", "seconds"])
    best, wait = -1.0, 0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot = n = 0
        for x, s_, fd, y in tr_dl:
            y = y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(**model_inputs(model, x.to(device), s_.to(device), fd.to(device))), y)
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
            torch.save(dict(state_dict=model.state_dict(),
                            config=dict(model="FusionCNN", inputs=list(inputs), n_classes=4),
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
