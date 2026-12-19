/* Sketchread -- draw on the canvas, the CNN reports what it thinks it is.
 *
 * Coordinates: strokes are stored in a UNIFORM-SCALE space -- offsets from the
 * canvas centre, divided by the shorter window dimension -- not as a fraction of
 * width and height separately. On a full-bleed canvas those are not the same
 * thing: normalising each axis by its own extent would squash a circle drawn on
 * a 1400x700 window into a 2:1 ellipse before the model ever saw it. One divisor
 * for both axes keeps the aspect ratio intact, and anchoring to the centre means
 * a resize rescales the drawing instead of stranding it off-screen.
 *
 * Storing points rather than display pixels also lets preprocess.js rasterise
 * from the original geometry at its own resolution, instead of resampling the
 * screen bitmap (which would bake the pen width and device pixel ratio into the
 * model's input).
 *
 * That is why the brush-size buttons are cosmetic as far as the model goes:
 * every stroke is re-rendered at the one pen width the training data used, so a
 * fat nib changes how the canvas looks but not what the network receives.
 */

import { loadNet } from "./net.js";
import { strokesToTensor, inkStats, SIZE } from "./preprocess.js";

const pad = document.getElementById("pad");
const ctx = pad.getContext("2d");
const seen = document.getElementById("seen");
const sctx = seen.getContext("2d");

const el = {
  bars: document.getElementById("bars"),
  sizes: document.getElementById("sizes"),
  empty: document.getElementById("empty"),
  topLabel: document.getElementById("topLabel"),
  topConf: document.getElementById("topConf"),
  inkMeta: document.getElementById("inkMeta"),
  hint: document.getElementById("hint"),
  rCount: document.getElementById("rCount"),
  undo: document.getElementById("undo"),
  clear: document.getElementById("clear"),
  pencil: document.getElementById("toolPencil"),
  eraser: document.getElementById("toolEraser"),
};

const NIBS = [0.0045, 0.0075, 0.0125, 0.0200];   // pen widths, as a fraction of the short side
const ERASE_R = 0.028;
const IDLE_MS = 70;

let strokes = [];          // [[{x,y}, ...], ...] in centred, uniformly scaled units
let current = null;
let tool = "pencil";
let nib = 1;
let net = null;
let rows = new Map();
let W = 0, H = 0, S = 1;   // css size and the shared divisor
let timer = 0;

/* ------------------------------------------------------- coordinate space */

const toScreenX = (x) => x * S + W / 2;
const toScreenY = (y) => y * S + H / 2;

function pointFrom(e) {
  const r = pad.getBoundingClientRect();
  return {
    x: (e.clientX - r.left - W / 2) / S,
    y: (e.clientY - r.top - H / 2) / S,
  };
}

/* ----------------------------------------------------------------- canvas */

function resize() {
  W = window.innerWidth;
  H = window.innerHeight;
  S = Math.max(1, Math.min(W, H));
  const dpr = window.devicePixelRatio || 1;
  pad.width = Math.round(W * dpr);
  pad.height = Math.round(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  redraw();
}

function redraw() {
  ctx.clearRect(0, 0, W, H);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#fafafa";
  ctx.lineWidth = Math.max(1, S * NIBS[nib]);
  for (const s of strokes) {
    if (!s.length) continue;
    ctx.beginPath();
    ctx.moveTo(toScreenX(s[0].x), toScreenY(s[0].y));
    if (s.length === 1) ctx.lineTo(toScreenX(s[0].x) + 0.01, toScreenY(s[0].y));
    else for (let i = 1; i < s.length; i++) ctx.lineTo(toScreenX(s[i].x), toScreenY(s[i].y));
    ctx.stroke();
  }
}

/* ------------------------------------------------------------------- tools */

function setTool(next) {
  tool = next;
  el.pencil.setAttribute("aria-pressed", String(tool === "pencil"));
  el.eraser.setAttribute("aria-pressed", String(tool === "eraser"));
  pad.style.cursor = tool === "eraser" ? "cell" : "crosshair";
}

function buildSizes() {
  NIBS.forEach((frac, i) => {
    const b = document.createElement("button");
    b.className = "sizeBtn";
    b.type = "button";
    b.title = `Size ${i + 1}`;
    b.setAttribute("aria-pressed", String(i === nib));
    const dot = document.createElement("i");
    const d = Math.max(3, Math.round(frac * 700));
    dot.style.width = dot.style.height = `${d}px`;
    b.append(dot);
    b.addEventListener("click", () => {
      nib = i;
      [...el.sizes.children].forEach((c, j) =>
        c.setAttribute("aria-pressed", String(j === i)));
      redraw();
    });
    el.sizes.append(b);
  });
}

/** Delete whole strokes near the cursor -- vector strokes have no pixels to rub out. */
function eraseAt(p) {
  const before = strokes.length;
  strokes = strokes.filter((s) => !s.some((q) =>
    Math.hypot(q.x - p.x, q.y - p.y) < ERASE_R));
  if (strokes.length !== before) {
    redraw();
    schedule(0);
  }
}

/* ------------------------------------------------------------------ input */

pad.addEventListener("pointerdown", (e) => {
  pad.setPointerCapture(e.pointerId);
  const p = pointFrom(e);
  if (tool === "eraser") { current = "erasing"; eraseAt(p); return; }
  current = [p];
  strokes.push(current);
  redraw();
  schedule();
});

pad.addEventListener("pointermove", (e) => {
  if (!current) return;
  if (tool === "eraser") { eraseAt(pointFrom(e)); return; }
  // Coalesced events give the full input trail between frames, so fast strokes
  // keep their curvature instead of becoming a chain of long straight segments.
  const pts = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
  for (const q of pts.length ? pts : [e]) current.push(pointFrom(q));
  redraw();
  schedule();
});

function endStroke(e) {
  if (!current) return;
  current = null;
  if (e && pad.hasPointerCapture?.(e.pointerId)) pad.releasePointerCapture(e.pointerId);
  schedule(0);
}
pad.addEventListener("pointerup", endStroke);
pad.addEventListener("pointercancel", endStroke);

el.undo.addEventListener("click", () => { strokes.pop(); redraw(); schedule(0); });
el.clear.addEventListener("click", () => { strokes = []; current = null; redraw(); schedule(0); });
el.pencil.addEventListener("click", () => setTool("pencil"));
el.eraser.addEventListener("click", () => setTool("eraser"));

window.addEventListener("keydown", (e) => {
  if (e.key === "z" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); el.undo.click(); }
  else if (e.key === "Delete" || e.key === "Escape") el.clear.click();
  else if (e.key === "p" || e.key === "P") setTool("pencil");
  else if (e.key === "e" || e.key === "E") setTool("eraser");
});

window.addEventListener("resize", resize);

/* ------------------------------------------------------------- prediction */

function schedule(delay = IDLE_MS) {
  clearTimeout(timer);
  timer = setTimeout(predict, delay);
}

function predict() {
  const hasInk = strokes.some((s) => s.length > 0);
  el.undo.disabled = el.clear.disabled = !hasInk;
  el.empty.hidden = hasInk;

  const r = hasInk ? strokesToTensor(strokes) : null;
  if (!r) {
    sctx.clearRect(0, 0, SIZE, SIZE);
    el.inkMeta.textContent = "empty";
    el.topLabel.textContent = "—";
    el.topLabel.classList.add("idle");
    el.topConf.textContent = "";
    for (const [, row] of rows) setRow(row, 0, false);
    return;
  }

  // Show the exact input, not a prettied-up version of it: if the model is
  // confused, this panel is usually the reason, and hiding it would hide that.
  const img = sctx.createImageData(SIZE, SIZE);
  for (let i = 0; i < SIZE * SIZE; i++) {
    const v = r.bytes[i];
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
    img.data[i * 4 + 3] = 255;
  }
  sctx.putImageData(img, 0, 0);
  el.inkMeta.textContent = `${inkStats(r.bytes).nonzero} px inked`;

  if (!net) return;
  const ranked = net.predict(r.tensor);
  const best = ranked[0];
  el.topLabel.textContent = best.label;
  el.topLabel.classList.remove("idle");
  el.topConf.textContent = `${(best.p * 100).toFixed(1)}%`;
  for (const { label, p } of ranked) setRow(rows.get(label), p, label === best.label);
}

function setRow(row, p, isTop) {
  if (!row) return;
  row.fill.style.width = `${(p * 100).toFixed(1)}%`;
  row.pc.textContent = p >= 0.001 ? (p * 100).toFixed(1) : "–";
  row.div.classList.toggle("top", isTop && p > 0);
}

/* Rows stay in a fixed order rather than re-sorting on every frame: a list that
 * reshuffles as the stroke moves is hard to read and draws the eye away from the
 * drawing. The leader is called out by weight and colour instead. */
function buildRows(classes) {
  el.bars.innerHTML = "";
  rows = new Map();
  for (const label of classes) {
    const div = document.createElement("div");
    div.className = "rRow";
    const nm = document.createElement("span");
    nm.className = "nm";
    nm.textContent = label;
    const pc = document.createElement("span");
    pc.className = "pc";
    pc.textContent = "–";
    const track = document.createElement("span");
    track.className = "track";
    const fill = document.createElement("span");
    fill.className = "fill";
    track.append(fill);
    div.append(nm, pc, track);
    el.bars.append(div);
    rows.set(label, { div, pc, fill });
  }
}

/* ------------------------------------------------------------------- boot */

buildSizes();
setTool("pencil");
resize();
// Layout settles a frame after first paint; size again so the canvas is not
// measured against a window that has not been laid out yet.
requestAnimationFrame(resize);

try {
  net = await loadNet("./models");
  buildRows(net.classes);
  el.hint.textContent = `${net.classes.length} shapes`;
  el.rCount.textContent = `${net.classes.length} classes`;
  el.topLabel.classList.add("idle");
  predict();
} catch (e) {
  el.hint.textContent = "model failed to load";
  el.rCount.textContent = "";
  el.topLabel.textContent = "unavailable";
  throw e;
}
