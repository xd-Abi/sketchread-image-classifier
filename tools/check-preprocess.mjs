/* Check that src/preprocess.js reproduces the dataset's normalisation.
 *
 * Measured from real Quick, Draw! rows, the targets are:
 *   ink bounding box: longest side 26 px, inside a 28x28 field
 *   ink centre: (13.5, 13.5)
 *   non-zero pixels per drawing: ~229-250, mean pixel value ~43-50
 *
 * The bounding box is measured on *rendered ink*, stroke width included -- so a
 * correct implementation must account for the pen's own thickness, not just
 * scale the bare point bounds. That is exactly the kind of off-by-a-stroke that
 * this test exists to catch.
 */

import { createCanvas } from "@napi-rs/canvas";
import path from "node:path";
import { pathToFileURL } from "node:url";

globalThis.document = {
  createElement: (tag) => {
    if (tag !== "canvas") throw new Error(`stub cannot create <${tag}>`);
    return createCanvas(1, 1);
  },
};

const root = path.resolve(import.meta.dirname, "..");
const { strokesToTensor, inkStats, SIZE } =
  await import(pathToFileURL(path.join(root, "src", "preprocess.js")).href);

/* ---- synthetic drawings, in normalised 0..1 pad coordinates ---- */

const line = (x0, y0, x1, y1, n = 24) =>
  Array.from({ length: n }, (_, i) => ({
    x: x0 + (x1 - x0) * (i / (n - 1)),
    y: y0 + (y1 - y0) * (i / (n - 1)),
  }));

const circle = (cx, cy, r, n = 40) =>
  Array.from({ length: n }, (_, i) => ({
    x: cx + r * Math.cos((i / (n - 1)) * 2 * Math.PI),
    y: cy + r * Math.sin((i / (n - 1)) * 2 * Math.PI),
  }));

const DRAWINGS = {
  // A house: gable roof over a box -- the shape the dataset renders ~26px tall.
  house: [
    line(0.25, 0.50, 0.50, 0.28), line(0.50, 0.28, 0.75, 0.50),
    line(0.25, 0.50, 0.25, 0.78), line(0.75, 0.50, 0.75, 0.78),
    line(0.25, 0.78, 0.75, 0.78),
  ],
  // Wide and short: exercises the "only the longer side reaches 26" rule.
  wide: [line(0.10, 0.50, 0.90, 0.50), line(0.10, 0.58, 0.90, 0.58)],
  // Tall and narrow: the same rule on the other axis.
  tall: [line(0.50, 0.08, 0.50, 0.92), line(0.58, 0.08, 0.58, 0.92)],
  circle: [circle(0.5, 0.5, 0.3)],
  // Drawn small and off to one corner: normalisation must erase that entirely.
  cornered: [
    line(0.05, 0.05, 0.20, 0.05), line(0.20, 0.05, 0.20, 0.22),
    line(0.20, 0.22, 0.05, 0.22), line(0.05, 0.22, 0.05, 0.05),
  ],
  dot: [[{ x: 0.5, y: 0.5 }]],
};

/* ---- measure ---- */

function bbox(bytes) {
  let x0 = 99, y0 = 99, x1 = -1, y1 = -1;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      if (bytes[y * SIZE + x] > 0) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  return { x0, y0, x1, y1, w: x1 - x0 + 1, h: y1 - y0 + 1 };
}

function centre(bytes) {
  let sx = 0, sy = 0, s = 0;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const v = bytes[y * SIZE + x];
      sx += x * v; sy += y * v; s += v;
    }
  }
  return s ? { x: sx / s, y: sy / s } : { x: NaN, y: NaN };
}

const CURVY = new Set(["house", "circle"]);   // axis-aligned shapes render crisply
const ramp = " .:-=+*#%@";
let fail = 0;

console.log("drawing      long  w x h   centre         nonzero  mean  inkMean  verdict");
console.log("-".repeat(78));

for (const [name, strokes] of Object.entries(DRAWINGS)) {
  const r = strokesToTensor(strokes);
  if (!r) { console.log(`${name}: produced no tensor`); fail++; continue; }

  const b = bbox(r.bytes);
  const c = centre(r.bytes);
  const st = inkStats(r.bytes);
  const long = Math.max(b.w, b.h);

  const problems = [];
  // A single dot has no extent to normalise, so the box rule cannot apply to it.
  if (name !== "dot") {
    if (long < 25 || long > 27) problems.push(`long side ${long}, want 26`);
    const bcx = (b.x0 + b.x1 + 1) / 2, bcy = (b.y0 + b.y1 + 1) / 2;
    if (Math.abs(bcx - 14) > 0.75 || Math.abs(bcy - 14) > 0.75) {
      problems.push(`box centre off (${bcx.toFixed(1)}, ${bcy.toFixed(1)})`);
    }
    if (b.x0 < 1 || b.y0 < 1 || b.x1 > 26 || b.y1 > 26) {
      problems.push(`touches the frame (${b.x0},${b.y0})-(${b.x1},${b.y1})`);
    }
    // Mean value among inked pixels is the engine-independent proxy for pen
    // thickness; the dataset sits in a tight 142-165 band (median 151). Only the
    // curved/diagonal shapes are comparable -- axis-aligned lines render crisply
    // and read artificially high, so they are reported but not asserted.
    if (CURVY.has(name) && (st.meanInk < 135 || st.meanInk > 175)) {
      problems.push(`pen thickness off: inkMean ${st.meanInk.toFixed(0)}, dataset 142-165`);
    }
  }
  if (problems.length) fail++;

  console.log(
    `${name.padEnd(12)} ${String(long).padStart(4)}  ${String(b.w).padStart(2)}x${String(b.h).padEnd(2)}  ` +
    `(${c.x.toFixed(1)},${c.y.toFixed(1)})`.padEnd(14) +
    ` ${String(st.nonzero).padStart(5)}  ${st.mean.toFixed(1).padStart(5)}  ` +
    `${st.meanInk.toFixed(0).padStart(6)}   ` +
    (problems.length ? "FAIL: " + problems.join("; ") : "ok"),
  );
}

console.log("\nhouse, as the network receives it:");
const h = strokesToTensor(DRAWINGS.house);
for (let y = 0; y < SIZE; y++) {
  let row = "  ";
  for (let x = 0; x < SIZE; x++) row += ramp[Math.min(9, (h.bytes[y * SIZE + x] * 10) >> 8)];
  console.log(row);
}

console.log(
  `\ndataset reference: long side 26, centre (13.5,13.5), ` +
  `nonzero ~229-250, mean ~43-50`,
);
if (fail) {
  console.error(`\nFAIL: ${fail} drawing(s) do not match the dataset normalisation`);
  process.exit(1);
}
console.log("\nPASS: geometry matches the dataset normalisation");
