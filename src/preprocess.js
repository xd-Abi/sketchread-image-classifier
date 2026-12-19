/* Turn pen strokes into the exact 28x28 tensor the model was trained on.
 *
 * This is the component most likely to silently ruin everything, so the numbers
 * here are measured from the Quick, Draw! bitmaps rather than assumed. Over a
 * sample of real dataset rows:
 *
 *   longest side of the ink bounding box = 26 px in 99.5% of drawings (never 28)
 *   ink centred at (13.5, 13.5), i.e. the exact middle of the 28x28 field
 *   aspect ratio preserved (height and width differ; only the longer one hits 26)
 *   ~229-250 non-zero pixels per drawing, mean pixel value ~43-50
 *
 * So: scale the ink so its LONGER side is 26, centre it, keep aspect. Note this
 * is NOT the MNIST convention (20x20 box positioned by centre of mass) -- using
 * that here would mis-scale every drawing by roughly 30%.
 *
 * Two things make that harder than it sounds, and both are handled by fitting
 * twice rather than by a fudge factor:
 *
 *  1. The 26px figure is measured on *rendered ink*, so the pen's own width
 *     counts. Scaling the bare point bounds to 26 overshoots by a stroke width.
 *  2. Antialiasing spreads ink past the geometric edge, and how far depends on
 *     the engine's downscale filter -- which differs between WebView2, Chromium
 *     and the headless canvas the tests use. A constant tuned against one of
 *     them would be wrong in the others.
 *
 * So the first pass renders with an estimate, measures where the ink actually
 * landed, and the second pass corrects scale and centre from that measurement.
 * The result matches the dataset in any engine without knowing its filter.
 */

export const SIZE = 28;      // model input is SIZE x SIZE
export const BOX = 26;       // rendered ink spans BOX px, centred in SIZE
const SS = 4;                // supersample factor: render big, then downscale
const STROKE_PX = 1.55;      // pen width in final 28x28 pixels

const big = document.createElement("canvas");
big.width = big.height = SIZE * SS;
const bg = big.getContext("2d", { willReadFrequently: true });

const small = document.createElement("canvas");
small.width = small.height = SIZE;
const sg = small.getContext("2d", { willReadFrequently: true });

const bytes = new Uint8ClampedArray(SIZE * SIZE);
const tensor = new Float32Array(SIZE * SIZE);

/** Tight bounding box of all stroke points, or null if there is no ink. */
export function strokeBounds(strokes) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of strokes) {
    for (const p of s) {
      if (p.x < x0) x0 = p.x;
      if (p.y < y0) y0 = p.y;
      if (p.x > x1) x1 = p.x;
      if (p.y > y1) y1 = p.y;
    }
  }
  return x0 === Infinity ? null : { x0, y0, x1, y1 };
}

/** Render strokes so source point (cx, cy) sits at the field centre. */
function rasterise(strokes, scale, cx, cy) {
  bg.setTransform(1, 0, 0, 1, 0, 0);
  bg.fillStyle = "#000";
  bg.fillRect(0, 0, big.width, big.height);

  const half = (SIZE * SS) / 2;
  bg.setTransform(scale, 0, 0, scale, half - cx * scale, half - cy * scale);
  bg.strokeStyle = "#fff";
  bg.lineCap = "round";
  bg.lineJoin = "round";
  bg.lineWidth = (STROKE_PX * SS) / scale;   // constant width in final pixels

  for (const s of strokes) {
    bg.beginPath();
    bg.moveTo(s[0].x, s[0].y);
    if (s.length === 1) bg.lineTo(s[0].x + 1e-6, s[0].y);   // lone dot
    else for (let i = 1; i < s.length; i++) bg.lineTo(s[i].x, s[i].y);
    bg.stroke();
  }

  // Box-filter down to 28x28; this mirrors the dataset's render-large-then-shrink
  // pipeline and is what produces the soft grey edges the model expects.
  sg.setTransform(1, 0, 0, 1, 0, 0);
  sg.imageSmoothingEnabled = true;
  sg.imageSmoothingQuality = "high";
  sg.clearRect(0, 0, SIZE, SIZE);
  sg.drawImage(big, 0, 0, SIZE, SIZE);

  const px = sg.getImageData(0, 0, SIZE, SIZE).data;
  for (let i = 0; i < SIZE * SIZE; i++) bytes[i] = px[i * 4];  // r == g == b
  return bytes;
}

/** Bounding box of non-zero pixels in a SIZE x SIZE buffer, or null if blank. */
function inkBox(buf) {
  let x0 = SIZE, y0 = SIZE, x1 = -1, y1 = -1;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      if (buf[y * SIZE + x] > 0) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < 0) return null;
  // +1 on each side because a lit pixel covers its whole cell.
  return { x0, y0, x1, y1, w: x1 - x0 + 1, h: y1 - y0 + 1 };
}

/**
 * Rasterise strokes into a Float32Array of SIZE*SIZE values in [0,1],
 * normalised the way the dataset is. Returns null when nothing is drawn.
 * Also returns the 28x28 bytes, so the UI can show what the net actually sees.
 */
export function strokesToTensor(strokes) {
  const live = strokes.filter((s) => s.length > 0);
  if (live.length === 0) return null;

  const b = strokeBounds(live);
  if (!b) return null;

  // A dot or a perfectly straight line has zero extent on one axis; clamp so the
  // scale stays finite and such marks keep a sane size instead of exploding.
  const w = Math.max(b.x1 - b.x0, 1e-2);
  const h = Math.max(b.y1 - b.y0, 1e-2);

  // Pass 1: estimate. Subtracting the pen width is the right first guess, since
  // the pen adds half its width beyond the points at each end.
  let scale = ((BOX - STROKE_PX) * SS) / Math.max(w, h);
  let cx = (b.x0 + b.x1) / 2;
  let cy = (b.y0 + b.y1) / 2;
  rasterise(live, scale, cx, cy);

  // Pass 2: correct from where the ink actually landed, antialiasing included.
  const m = inkBox(bytes);
  if (m) {
    const long = Math.max(m.w, m.h);
    if (long > 0) {
      // Recover the ink's true centre in source coordinates before changing the
      // scale, so the shift and the rescale do not fight each other.
      const half = SIZE / 2;
      const inkCx = cx + ((m.x0 + m.x1 + 1) / 2 - half) / (scale / SS);
      const inkCy = cy + ((m.y0 + m.y1 + 1) / 2 - half) / (scale / SS);
      scale *= BOX / long;
      cx = inkCx;
      cy = inkCy;
      rasterise(live, scale, cx, cy);
    }
  }

  for (let i = 0; i < SIZE * SIZE; i++) tensor[i] = bytes[i] / 255;
  return { tensor, bytes };
}

/** Ink statistics, for comparing live drawings against the dataset's figures. */
export function inkStats(buf) {
  let nonzero = 0, sum = 0, inkSum = 0;
  for (const v of buf) {
    if (v > 0) { nonzero++; inkSum += v; }
    sum += v;
  }
  return {
    nonzero,
    mean: sum / buf.length,
    meanInk: nonzero ? inkSum / nonzero : 0,
  };
}

export { inkBox };
