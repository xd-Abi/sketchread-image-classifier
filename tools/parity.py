"""Write a parity fixture: fixed inputs and the logits PyTorch produces for them.

Pairs with tools/parity.mjs, which pushes the same inputs through src/net.js and
requires the results to match. Inputs are drawn from the real test split rather
than from noise, so the check exercises the activation ranges the model actually
sees.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train import CNN, MLP, SIZE, load_split, fold_bn  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


class FoldedCNN(torch.nn.Module):
    """The exported network: BN folded in, dropout gone. This is what JS runs."""

    def __init__(self, src: CNN):
        super().__init__()
        import torch.nn as nn
        self.convs = nn.ModuleList()
        for conv, bn in ((src.c1, src.b1), (src.c2, src.b2), (src.c3, src.b3)):
            w, b = fold_bn(conv, bn)
            c = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size[0],
                          padding=conv.padding[0], bias=True)
            c.weight.data, c.bias.data = w, b
            self.convs.append(c)
        self.f1, self.f2 = src.f1, src.f2

    def forward(self, x):
        import torch.nn.functional as F
        for c in self.convs:
            x = F.max_pool2d(F.relu(c(x)), 2)
        x = torch.flatten(x, 1)
        return self.f2(F.relu(self.f1(x)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--model", default=str(ROOT / "src" / "models"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    spec = json.loads((pathlib.Path(a.model) / "model.json").read_text(encoding="utf8"))
    classes, (_, _, (Xte, yte)) = load_split(pathlib.Path(a.data), a.seed)
    if classes != spec["classes"]:
        raise SystemExit("data classes do not match the exported model")

    # Rebuild the exported graph straight from model.bin, so the fixture reflects
    # the shipped weights rather than whatever is left in memory after training.
    raw = np.frombuffer((pathlib.Path(a.model) / "model.bin").read_bytes(), dtype="<f4")
    model = _from_blob(spec, raw)
    model.eval()

    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(Xte), size=min(a.n, len(Xte)), replace=False)
    x = Xte[idx].to(torch.float32).div(255).reshape(-1, 1, SIZE, SIZE)
    with torch.no_grad():
        logits = model(x)

    pathlib.Path(a.out).write_text(json.dumps({
        "classes": classes,
        "inputs": x.reshape(len(idx), -1).tolist(),
        "logits": logits.tolist(),
    }), encoding="utf8")
    print(f"wrote fixture with {len(idx)} inputs -> {a.out}")
    return 0


def _from_blob(spec, raw):
    """Reconstruct the exported layer stack from the flat weight blob."""
    import torch.nn as nn

    class Exported(nn.Module):
        def __init__(self):
            super().__init__()
            self.ops = []
            self.mods = nn.ModuleList()
            for L in spec["layers"]:
                if L["type"] == "conv":
                    m = nn.Conv2d(L["in"], L["out"], L["k"], padding=L["pad"], bias=True)
                    m.weight.data = torch.from_numpy(
                        raw[L["w"]["off"]:L["w"]["off"] + L["w"]["len"]].copy()
                    ).reshape(L["out"], L["in"], L["k"], L["k"])
                    m.bias.data = torch.from_numpy(
                        raw[L["b"]["off"]:L["b"]["off"] + L["b"]["len"]].copy())
                    self.mods.append(m)
                    self.ops.append(("mod", len(self.mods) - 1))
                elif L["type"] == "dense":
                    m = nn.Linear(L["in"], L["out"])
                    m.weight.data = torch.from_numpy(
                        raw[L["w"]["off"]:L["w"]["off"] + L["w"]["len"]].copy()
                    ).reshape(L["out"], L["in"])
                    m.bias.data = torch.from_numpy(
                        raw[L["b"]["off"]:L["b"]["off"] + L["b"]["len"]].copy())
                    self.mods.append(m)
                    self.ops.append(("mod", len(self.mods) - 1))
                else:
                    self.ops.append((L["type"], L.get("k", 0)))

        def forward(self, x):
            import torch.nn.functional as F
            for kind, arg in self.ops:
                if kind == "mod":
                    x = self.mods[arg](x)
                elif kind == "relu":
                    x = F.relu(x)
                elif kind == "maxpool":
                    x = F.max_pool2d(x, arg)
                elif kind == "flatten":
                    x = torch.flatten(x, 1)
                else:
                    raise ValueError(f"unknown layer {kind}")
            return x

    return Exported()


if __name__ == "__main__":
    sys.exit(main())
