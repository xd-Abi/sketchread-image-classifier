# Sketchread

*An experiment in building an image classifier end to end — collecting the
training data, training the network, and running it live in a desktop app.*

![Sketchread recognising a hand-drawn house](assets/screenshot.png)

A desktop app that recognises doodles. Draw a house, a windmill, a cat — anything
from its vocabulary — and a convolutional network reports how confident it is in
each class, live, as you draw.

Tauri v2 shell (Rust) + a plain ES-module frontend with no bundler and no npm
frontend dependencies. Training is PyTorch; inference is a hand-written forward
pass in JavaScript.

---

## Running it

```bash
npm install
npm run dev          # tauri dev
```

The trained model is committed under `src/models/`, so the app runs without
touching Python. Note that Tauri's dev watcher only watches `src-tauri`, so
**frontend edits are not hot-reloaded** — restart `npm run dev` after changing
anything in `src/`.

## The data

Google's [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset)
dataset (CC BY 4.0): 50M doodles drawn in a browser across 345 categories. It is
the right dataset for this because it is made of exactly the thing the app
receives — quick sketches drawn with a pointer, not photographs or clean icons.

```bash
npm run data                                   # 12 classes x 8000 drawings
npm run data -- --per-class 25000              # more
npm run data -- --classes house windmill cat   # different vocabulary
```

Each category is a `.npy` of shape `(N, 784)`, uint8 — one row per drawing, 28x28
greyscale. The full files are ~90-110 MB each, which would be ~1.2 GB for twelve
classes, so `tools/fetch_data.py` doesn't download them. A `.npy` is a short
header followed by raw contiguous rows and the bucket honours HTTP `Range`, so it
reads an exact slice of rows instead: 8000 drawings per class is 6 MB, not 100 MB.

The rows in each file are **not** shuffled — they cluster by time, and therefore
by country and drawing style — so taking the first N would quietly bias the
training set. The fetcher takes 16 windows spread across the whole file instead.

## Preprocessing: the part that actually decides whether this works

A classifier trained on this dataset can score beautifully on its own test split
and still fail on your drawings, because what reaches it from a canvas is scaled
and centred differently from what it trained on. So the normalisation was
measured off real dataset rows rather than assumed:

| property | measured value |
|---|---|
| longest side of ink bounding box | **26 px** in 99.5% of drawings (never 28) |
| ink centre | exactly (13.5, 13.5) |
| aspect ratio | preserved; only the longer side reaches 26 |
| non-zero pixels per drawing | ~229–250 |
| mean pixel value | ~43–50 |

So: scale the bounding box until its **longer** side is 26, centre it in 28x28,
keep the aspect ratio. This is *not* MNIST's convention (a 20x20 box placed by
centre of mass); using that here would mis-scale every drawing by about 30%.

`src/preprocess.js` implements exactly that. The last two rows of the table are
what pin down stroke thickness, which no amount of reasoning settles — the app
shows live ink statistics under the 28x28 preview so `STROKE_PX` can be checked
against the dataset instead of eyeballed.

Strokes are stored as normalised points, never as display pixels, so the
preprocessor rasterises from the original geometry at its own resolution rather
than resampling the screen bitmap (which would bake in the display's stroke width
and device pixel ratio).

That is also why the brush-size buttons are cosmetic as far as the model is
concerned: every stroke is re-rendered at the one pen width the training data
used, so a fat nib changes how the pad looks but not what the network receives.
Passing the display width through instead would cost accuracy for no benefit.

The eraser removes whole strokes rather than rubbing out pixels, which is the
honest behaviour for vector strokes — there is no bitmap underneath to erase.

## The network

```
conv 1->32  3x3 pad1 + BN + ReLU + maxpool2   ->  32 x 14 x 14
conv 32->64 3x3 pad1 + BN + ReLU + maxpool2   ->  64 x  7 x  7
conv 64->128 3x3 pad1 + BN + ReLU + maxpool2  -> 128 x  3 x  3
flatten 1152 -> dropout -> dense 256 + ReLU -> dropout -> dense 12
```

Batch normalisation is used while training and **folded into the preceding
convolution on export**, which is exact for inference — at eval time BN is just a
per-channel affine map, which is precisely what a conv's weights and bias already
express. That keeps `src/net.js` down to conv, ReLU, maxpool and dense.

Training augments with a mild random affine (±12°, ±12% scale, ±2 px) because
people don't draw at the dataset's exact scale and angle.

```bash
npm run baseline     # MLP, for a number the CNN has to beat
npm run train        # CNN, exports to src/models/
```

## What it scores

12 classes, 8000 drawings each, split 80/10/10 stratified by class. The test split
is held out from training and from model selection.

| model | parameters | held-out test accuracy |
|---|---|---|
| MLP baseline (784-256-128-12) | 134k | 88.31% |
| CNN (shipped) | 391k | **96.55%** |

Per-class recall runs 92.1% (key) to 99.0% (house). The largest remaining
confusions are `tree -> windmill`, `umbrella -> tree` and `key -> fish` — all
pairs that are genuinely ambiguous as 28x28 doodles, which is the reassuring
answer; a model confusing `house` with `bicycle` would mean something was wired
wrong.

## Checks

```bash
npm run check                # all three
npm run check:preprocess     # 28x28 matches the dataset's normalisation
npm run check:endtoend       # strokes -> preprocess -> net, on synthetic doodles
npm run check:parity         # src/net.js agrees with PyTorch
```

These cover the three ways this project can break without anything appearing to
go wrong:

- **Normalisation drift** — `check:preprocess` asserts the rendered ink has a
  longest side of exactly 26 px, is centred, clears the frame, and that pen
  thickness lands in the dataset's band. It found two real bugs when first
  written: scaling the bare point bounds (which overshot by a stroke width and
  clipped the frame) and centring a zero-extent box (which put a single dot in
  the corner).
- **A model that only works on dataset files** — `check:endtoend` draws synthetic
  house, ladder, tree, umbrella, sailboat and bicycle strokes and runs them
  through the shipped code path. 6/6 recognised.
- **Silently wrong inference** — `check:parity` gets 24/24 top-1 agreement with a
  max probability delta of 2.4e-7.

### Why not TensorFlow.js or ONNX Runtime

Both would drag npm, a build step and vendored WASM into a frontend that
currently has zero dependencies, for an architecture that is small and fixed. The
forward pass is ~120 lines and runs in a few milliseconds.

The real cost of hand-writing inference is that it fails *silently*: a transposed
weight matrix or a wrong flatten order produces plausible nonsense, which from
the UI is indistinguishable from a model that trained badly. So that failure mode
is a test:

```bash
.venv/Scripts/python.exe tools/parity.py --out fixture.json
node tools/parity.mjs fixture.json
```

PyTorch and `src/net.js` are pushed the same inputs and must agree.

## Layout

```
src/
  index.html  styles.css
  app.js         drawing pad, tools, live prediction, score list
  preprocess.js  strokes -> the exact 28x28 the model trained on
  net.js         forward pass: conv / relu / maxpool / dense
  models/        model.json + model.bin (committed)
tools/
  fetch_data.py  range-sliced Quick, Draw! sampler
  train.py       CNN + MLP baseline, confusion matrix, weight export
  parity.py      writes the PyTorch-vs-JS fixture
  parity.mjs     checks it
src-tauri/       Rust shell
```

## Python setup

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install numpy
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`data/` and `.venv/` are gitignored; `src/models/` is committed.
