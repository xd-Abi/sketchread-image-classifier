"""Fetch a sample of Google's Quick, Draw! bitmaps without downloading whole files.

Each category lives in the public bucket as a .npy of shape (N, 784), uint8 --
one row per drawing, 28x28 grayscale, no compression. That matters: the rows are
raw contiguous bytes after a short header, and the bucket honours HTTP Range, so
we can read an exact slice of rows instead of pulling ~100 MB per class.

The rows are NOT shuffled in the file (they cluster by time, and so by country and
drawing style), so taking the first N would quietly bias the training set. We take
many small chunks spread across the whole file instead.

Dataset: https://github.com/googlecreativelab/quickdraw-dataset  (CC BY 4.0, Google)
"""

import argparse
import ast
import pathlib
import sys
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

BUCKET = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap"
ROW_BYTES = 784  # 28 * 28 * uint8

# Distinct as *doodles*, not merely as words. `sun` and `flower` are deliberately
# absent: at 28x28 both are "blob with radial lines" and they trade accuracy away
# across the whole set. Add them later and watch the confusion matrix.
DEFAULT_CLASSES = [
    "house", "windmill", "tree", "car", "cat", "fish",
    "sailboat", "ladder", "umbrella", "key", "scissors", "bicycle",
]


def _get(url: str, start: int | None = None, end: int | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "sketch-classifier/1.0"})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def npy_layout(url: str) -> tuple[int, int, int]:
    """Return (data_offset, rows, cols) by parsing just the .npy header."""
    head = _get(url, 0, 255)
    if head[:6] != b"\x93NUMPY":
        raise ValueError(f"not a .npy file: {url}")
    major = head[6]
    if major == 1:
        hlen = int.from_bytes(head[8:10], "little")
        offset = 10 + hlen
        meta = ast.literal_eval(head[10:10 + hlen].decode("latin1").strip())
    else:
        hlen = int.from_bytes(head[8:12], "little")
        offset = 12 + hlen
        meta = ast.literal_eval(head[12:12 + hlen].decode("latin1").strip())
    if meta["descr"] not in ("|u1", "u1", "<u1"):
        raise ValueError(f"expected uint8 rows, got {meta['descr']}")
    if meta["fortran_order"]:
        raise ValueError("fortran-ordered file; row slicing would be wrong")
    rows, cols = meta["shape"]
    if cols != ROW_BYTES:
        raise ValueError(f"expected {ROW_BYTES} cols, got {cols}")
    return offset, rows, cols


def sample_class(name: str, want: int, chunks: int, seed: int) -> np.ndarray:
    url = f"{BUCKET}/{urllib.parse.quote(name)}.npy"
    offset, total, cols = npy_layout(url)
    want = min(want, total)

    # Spread `chunks` windows evenly over the file, each a run of consecutive rows.
    # Consecutive runs keep the number of HTTP requests small; spreading the runs
    # is what actually buys us a representative sample.
    chunks = max(1, min(chunks, want))
    per = want // chunks
    sizes = [per] * chunks
    for i in range(want - per * chunks):
        sizes[i] += 1

    rng = np.random.default_rng(seed)
    stride = total / chunks
    parts = []
    for i, n in enumerate(sizes):
        if n == 0:
            continue
        lo = int(i * stride)
        hi = min(int((i + 1) * stride), total) - n
        start_row = lo if hi <= lo else int(rng.integers(lo, hi + 1))
        a = offset + start_row * cols
        b = a + n * cols - 1
        raw = _get(url, a, b)
        if len(raw) != n * cols:
            raise IOError(f"{name}: asked {n * cols} bytes at {a}, got {len(raw)} "
                          "(server may have ignored the Range header)")
        parts.append(np.frombuffer(raw, dtype=np.uint8).reshape(n, cols))

    out = np.concatenate(parts, axis=0)
    print(f"  {name:<10} {out.shape[0]:>6} rows sampled from {total:>7} "
          f"({out.nbytes / 1048576:.1f} MB)", flush=True)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-class", type=int, default=8000)
    p.add_argument("--chunks", type=int, default=16, help="windows spread over each file")
    p.add_argument("--classes", nargs="*", default=DEFAULT_CLASSES)
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("\n".join(a.classes) + "\n", encoding="utf8")

    print(f"fetching {len(a.classes)} classes x {a.per_class} drawings")
    failed = []
    for name in a.classes:
        dest = out / f"{name.replace(' ', '_')}.npy"
        if dest.exists() and not a.force:
            have = np.load(dest, mmap_mode="r").shape[0]
            if have >= a.per_class:
                print(f"  {name:<10} {have:>6} rows cached")
                continue
        try:
            np.save(dest, sample_class(name, a.per_class, a.chunks, a.seed))
        except (urllib.error.URLError, urllib.error.HTTPError, ValueError, IOError) as e:
            print(f"  {name:<10} FAILED: {e}", flush=True)
            failed.append(name)

    if failed:
        print(f"\n{len(failed)} class(es) failed: {', '.join(failed)}")
        return 1
    print(f"\nwrote {a.out}/ ({sum(f.stat().st_size for f in out.glob('*.npy')) / 1048576:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
