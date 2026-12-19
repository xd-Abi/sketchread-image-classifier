"""Train the sketch classifier and export weights the browser can read.

Two architectures, on purpose. `--arch mlp` is a plain three-layer net that trains
in well under a minute; it exists so the CNN has a baseline to beat. Without it,
"the CNN reached 93%" is a number with nothing to compare against.

Batch normalisation is used during training but folded into the preceding
convolution on export, so src/net.js only has to implement conv, relu, maxpool
and dense. Folding is exact for inference -- BN at eval time is an affine map per
channel, which is precisely what a conv's weights and bias already express.
"""

import argparse
import json
import pathlib
import struct
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
SIZE = 28


# --------------------------------------------------------------------------- data

def load_split(data_dir: pathlib.Path, seed: int, val_frac=0.1, test_frac=0.1):
    classes = (data_dir / "classes.txt").read_text(encoding="utf8").split()
    xs, ys = [], []
    for i, name in enumerate(classes):
        f = data_dir / f"{name.replace(' ', '_')}.npy"
        if not f.exists():
            raise SystemExit(f"missing {f} -- run tools/fetch_data.py first")
        a = np.load(f)
        xs.append(a)
        ys.append(np.full(len(a), i, dtype=np.int64))
        print(f"  {name:<10} {len(a):>6}", flush=True)
    X = np.concatenate(xs)
    y = np.concatenate(ys)

    # Stratified split: shuffle within each class so every split sees every class
    # in proportion, regardless of how many rows each class contributed.
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for i in range(len(classes)):
        idx = np.flatnonzero(y == i)
        rng.shuffle(idx)
        n_te = int(len(idx) * test_frac)
        n_va = int(len(idx) * val_frac)
        te.append(idx[:n_te])
        va.append(idx[n_te:n_te + n_va])
        tr.append(idx[n_te + n_va:])
    out = []
    for part in (tr, va, te):
        p = np.concatenate(part)
        rng.shuffle(p)
        out.append((torch.from_numpy(X[p]), torch.from_numpy(y[p])))
    return classes, out


def augment(x, gen):
    """Mild random affine, applied per batch.

    People do not draw at the dataset's exact scale or angle, so a model trained
    on the raw bitmaps alone is brittle against a real hand. Kept deliberately
    small: a sketch rotated far enough stops looking like its own class.
    """
    n = x.shape[0]
    ang = (torch.rand(n, generator=gen) * 2 - 1) * (12 * np.pi / 180)
    scale = 1 + (torch.rand(n, generator=gen) * 2 - 1) * 0.12
    tx = (torch.rand(n, generator=gen) * 2 - 1) * (2.0 / (SIZE / 2))
    ty = (torch.rand(n, generator=gen) * 2 - 1) * (2.0 / (SIZE / 2))
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = cos; theta[:, 0, 1] = -sin; theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin; theta[:, 1, 1] = cos;  theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


# -------------------------------------------------------------------------- model

class CNN(nn.Module):
    def __init__(self, n_classes, drop=0.3):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1, bias=False);   self.b1 = nn.BatchNorm2d(32)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1, bias=False);  self.b2 = nn.BatchNorm2d(64)
        self.c3 = nn.Conv2d(64, 128, 3, padding=1, bias=False); self.b3 = nn.BatchNorm2d(128)
        self.f1 = nn.Linear(128 * 3 * 3, 256)
        self.f2 = nn.Linear(256, n_classes)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.b1(self.c1(x))), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.b2(self.c2(x))), 2)   # 14 -> 7
        x = F.max_pool2d(F.relu(self.b3(self.c3(x))), 2)   # 7  -> 3
        x = torch.flatten(x, 1)
        x = self.drop(x)
        x = F.relu(self.f1(x))
        x = self.drop(x)
        return self.f2(x)


class MLP(nn.Module):
    def __init__(self, n_classes, drop=0.2):
        super().__init__()
        self.f1 = nn.Linear(SIZE * SIZE, 256)
        self.f2 = nn.Linear(256, 128)
        self.f3 = nn.Linear(128, n_classes)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = torch.flatten(x, 1)
        x = self.drop(F.relu(self.f1(x)))
        x = self.drop(F.relu(self.f2(x)))
        return self.f3(x)


# ------------------------------------------------------------------------- export

def fold_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    """Collapse conv+BN into equivalent conv weights and bias (eval-time exact)."""
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * s.reshape(-1, 1, 1, 1)
    b = bn.bias - bn.running_mean * s
    if conv.bias is not None:
        b = b + conv.bias * s
    return w.detach(), b.detach()


def export(model, classes, out_dir: pathlib.Path, arch: str):
    model.eval()
    layers, blob = [], []

    def put(t):
        off = sum(len(x) for x in blob)
        flat = t.reshape(-1).to(torch.float32).numpy()
        blob.append(flat)
        return {"off": off, "len": len(flat)}

    with torch.no_grad():
        if arch == "cnn":
            for conv, bn in ((model.c1, model.b1), (model.c2, model.b2), (model.c3, model.b3)):
                w, b = fold_bn(conv, bn)
                layers.append({
                    "type": "conv", "in": conv.in_channels, "out": conv.out_channels,
                    "k": conv.kernel_size[0], "pad": conv.padding[0],
                    "w": put(w), "b": put(b),
                })
                layers.append({"type": "relu"})
                layers.append({"type": "maxpool", "k": 2})
            layers.append({"type": "flatten"})
            for i, lin in enumerate((model.f1, model.f2)):
                layers.append({
                    "type": "dense", "in": lin.in_features, "out": lin.out_features,
                    "w": put(lin.weight.detach()), "b": put(lin.bias.detach()),
                })
                if i == 0:
                    layers.append({"type": "relu"})
        else:
            layers.append({"type": "flatten"})
            for i, lin in enumerate((model.f1, model.f2, model.f3)):
                layers.append({
                    "type": "dense", "in": lin.in_features, "out": lin.out_features,
                    "w": put(lin.weight.detach()), "b": put(lin.bias.detach()),
                })
                if i < 2:
                    layers.append({"type": "relu"})

    weights = np.concatenate(blob).astype("<f4")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.bin").write_bytes(weights.tobytes())
    spec = {
        "arch": arch,
        "input": [1, SIZE, SIZE],
        "classes": classes,
        "layers": layers,
        "paramCount": int(len(weights)),
    }
    (out_dir / "model.json").write_text(json.dumps(spec, indent=1), encoding="utf8")
    print(f"exported {len(weights)} floats "
          f"({len(weights) * 4 / 1048576:.2f} MB) -> {out_dir}")
    return spec


# --------------------------------------------------------------------------- main

@torch.no_grad()
def accuracy(model, X, y, bs=1024):
    model.eval()
    correct = 0
    preds = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(torch.float32).div(255).reshape(-1, 1, SIZE, SIZE)
        p = model(xb).argmax(1)
        preds.append(p)
        correct += (p == y[i:i + bs]).sum().item()
    return correct / len(X), torch.cat(preds)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=["cnn", "mlp"], default="cnn")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "src" / "models"))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed + 1)

    print("loading data")
    classes, ((Xtr, ytr), (Xva, yva), (Xte, yte)) = load_split(pathlib.Path(a.data), a.seed)
    print(f"  train {len(Xtr)}  val {len(Xva)}  test {len(Xte)}  classes {len(classes)}")

    model = CNN(len(classes)) if a.arch == "cnn" else MLP(len(classes))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n{a.arch} with {n_params} parameters", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(Xtr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)

    best_val, best_state = 0.0, None
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        total_loss = 0.0
        for i in range(0, len(Xtr), a.batch):
            idx = perm[i:i + a.batch]
            xb = Xtr[idx].to(torch.float32).div(255).reshape(-1, 1, SIZE, SIZE)
            if not a.no_augment:
                xb = augment(xb, gen)
            yb = ytr[idx]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            opt.step()
            sched.step()
            total_loss += loss.item() * len(idx)
        va, _ = accuracy(model, Xva, yva)
        flag = ""
        if va > best_val:
            best_val = va
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            flag = "  <- best"
        print(f"  epoch {ep:>2}/{a.epochs}  loss {total_loss / len(Xtr):.4f}  val {va * 100:.2f}%{flag}", flush=True)

    if best_state:
        model.load_state_dict(best_state)

    te, preds = accuracy(model, Xte, yte)
    print(f"\nheld-out test accuracy: {te * 100:.2f}%  (best val {best_val * 100:.2f}%)")

    # A single average hides which classes the model actually confuses, and that
    # is the part that tells us what to fix.
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(yte.numpy(), preds.numpy()):
        cm[t, p] += 1
    w = max(len(c) for c in classes)
    print("\nconfusion (rows = truth, cols = predicted)")
    print(" " * (w + 2) + " ".join(f"{c[:4]:>4}" for c in classes))
    for i, c in enumerate(classes):
        print(f"  {c:<{w}} " + " ".join(f"{v:>4}" for v in cm[i]))
    print("\nper-class recall")
    for i, c in enumerate(classes):
        print(f"  {c:<{w}}  {cm[i, i] / max(cm[i].sum(), 1) * 100:5.1f}%")
    worst = sorted(
        ((cm[i, j], classes[i], classes[j]) for i in range(len(classes))
         for j in range(len(classes)) if i != j), reverse=True)[:5]
    print("\nbiggest confusions")
    for n, t, p in worst:
        print(f"  {n:>4}  {t} -> {p}")

    if not a.no_export:
        print()
        export(model, classes, pathlib.Path(a.out), a.arch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
