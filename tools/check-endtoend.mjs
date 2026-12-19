/* Push synthetic drawings through the whole shipped chain: strokes ->
 * preprocess.js -> net.js -> probabilities.
 *
 * The parity test proves src/net.js matches PyTorch, and the preprocessing test
 * proves the 28x28 is normalised like the dataset. Neither proves the model
 * recognises anything that came from a canvas rather than from the dataset file,
 * which is the gap that actually decides whether the app works. These strokes are
 * not a human hand -- they are clean geometry -- but they travel the exact code
 * path a real drawing does, so a broken link shows up here rather than in use.
 */

import { createCanvas } from "@napi-rs/canvas";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

globalThis.document = { createElement: () => createCanvas(1, 1) };

const root = path.resolve(import.meta.dirname, "..");
const { strokesToTensor } = await import(
  pathToFileURL(path.join(root, "src", "preprocess.js")).href);
const { Net } = await import(pathToFileURL(path.join(root, "src", "net.js")).href);

const dir = path.join(root, "src", "models");
const spec = JSON.parse(fs.readFileSync(path.join(dir, "model.json"), "utf8"));
const raw = fs.readFileSync(path.join(dir, "model.bin"));
const net = new Net(spec, new Float32Array(
  raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength)));

/* ---- synthetic doodles in normalised pad coordinates ---- */

const line = (x0, y0, x1, y1, n = 20) =>
  Array.from({ length: n }, (_, i) => ({
    x: x0 + (x1 - x0) * (i / (n - 1)), y: y0 + (y1 - y0) * (i / (n - 1)),
  }));

const arc = (cx, cy, r, a0, a1, n = 36) =>
  Array.from({ length: n }, (_, i) => {
    const t = a0 + (a1 - a0) * (i / (n - 1));
    return { x: cx + r * Math.cos(t), y: cy + r * Math.sin(t) };
  });

const TAU = Math.PI * 2;

const CASES = {
  house: [
    line(0.22, 0.48, 0.50, 0.24), line(0.50, 0.24, 0.78, 0.48),
    line(0.24, 0.46, 0.24, 0.80), line(0.76, 0.46, 0.76, 0.80),
    line(0.24, 0.80, 0.76, 0.80),
  ],
  ladder: [
    line(0.35, 0.10, 0.35, 0.90), line(0.65, 0.10, 0.65, 0.90),
    line(0.35, 0.25, 0.65, 0.25), line(0.35, 0.40, 0.65, 0.40),
    line(0.35, 0.55, 0.65, 0.55), line(0.35, 0.70, 0.65, 0.70),
  ],
  tree: [
    ...[0].map(() => arc(0.5, 0.40, 0.26, 0, TAU)),
    line(0.50, 0.64, 0.50, 0.92),
  ],
  umbrella: [
    arc(0.5, 0.52, 0.34, Math.PI, TAU),
    line(0.50, 0.52, 0.50, 0.88),
    arc(0.42, 0.86, 0.08, 0, Math.PI),
  ],
  sailboat: [
    line(0.50, 0.12, 0.50, 0.70),               // mast
    line(0.50, 0.14, 0.82, 0.66), line(0.82, 0.66, 0.50, 0.66),   // sail
    line(0.22, 0.70, 0.80, 0.70),               // deck
    line(0.22, 0.70, 0.34, 0.86), line(0.34, 0.86, 0.68, 0.86),
    line(0.68, 0.86, 0.80, 0.70),               // hull
  ],
  bicycle: [
    arc(0.26, 0.66, 0.20, 0, TAU), arc(0.74, 0.66, 0.20, 0, TAU),
    line(0.26, 0.66, 0.46, 0.66), line(0.46, 0.66, 0.38, 0.40),
    line(0.38, 0.40, 0.62, 0.40), line(0.62, 0.40, 0.74, 0.66),
    line(0.46, 0.66, 0.62, 0.40),
  ],
};

/* ---- report ---- */

let hits = 0;
const total = Object.keys(CASES).length;
console.log("drawn        predicted          confidence   runner-up");
console.log("-".repeat(64));

for (const [want, strokes] of Object.entries(CASES)) {
  const r = strokesToTensor(strokes);
  if (!r) { console.log(`${want}: no tensor`); continue; }
  const ranked = net.predict(r.tensor);
  const got = ranked[0];
  const ok = got.label === want;
  if (ok) hits++;
  console.log(
    `${want.padEnd(12)} ${got.label.padEnd(18)} ${(got.p * 100).toFixed(1).padStart(5)}%` +
    `       ${ranked[1].label} ${(ranked[1].p * 100).toFixed(1)}%` +
    (ok ? "" : `   <- wanted ${want}`),
  );
}

console.log(`\n${hits}/${total} synthetic drawings recognised`);
// These are clean geometry, not human strokes, so a miss or two is information
// rather than failure; a broken chain would miss nearly all of them.
if (hits < Math.ceil(total * 0.6)) {
  console.error("FAIL: the chain recognises almost nothing -- suspect preprocessing");
  process.exit(1);
}
console.log("PASS: strokes -> preprocess -> net works end to end");
