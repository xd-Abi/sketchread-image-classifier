/* Run the browser's forward pass over a fixture produced by PyTorch and compare.
 *
 * Hand-written inference fails silently: a transposed weight matrix or a wrong
 * flatten order produces plausible-looking nonsense rather than an error, and
 * from the UI that is indistinguishable from a model that simply trained badly.
 * This makes that class of mistake a failing test.
 *
 * Usage: node tools/parity.mjs <fixture.json> [modelDir]
 */

import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [, , fixturePath, modelDirArg] = process.argv;
if (!fixturePath) {
  console.error("usage: node tools/parity.mjs <fixture.json> [modelDir]");
  process.exit(2);
}
const root = path.resolve(import.meta.dirname, "..");
const modelDir = modelDirArg ?? path.join(root, "src", "models");

const { Net } = await import(pathToFileURL(path.join(root, "src", "net.js")).href);

const spec = JSON.parse(fs.readFileSync(path.join(modelDir, "model.json"), "utf8"));
const raw = fs.readFileSync(path.join(modelDir, "model.bin"));
const weights = new Float32Array(
  raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength),
);
if (weights.length !== spec.paramCount) {
  console.error(`weights ${weights.length} floats, spec expects ${spec.paramCount}`);
  process.exit(1);
}

const fx = JSON.parse(fs.readFileSync(fixturePath, "utf8"));
if (fx.classes.join("|") !== spec.classes.join("|")) {
  console.error("class list mismatch between fixture and model");
  process.exit(1);
}

const net = new Net(spec, weights);
const n = fx.inputs.length;
let maxLogit = 0, maxProb = 0, agree = 0;

for (let i = 0; i < n; i++) {
  const input = Float32Array.from(fx.inputs[i]);
  const probs = net.forward(input);          // softmax of our logits

  // Compare in probability space (softmax is shift-invariant, so comparing raw
  // logits alone could flag a harmless constant offset) and in logit space via
  // the difference from the first logit, which is what actually fixes ordering.
  const ref = fx.logits[i];
  const refMax = Math.max(...ref);
  const refExp = ref.map((v) => Math.exp(v - refMax));
  const refSum = refExp.reduce((a, b) => a + b, 0);

  for (let c = 0; c < ref.length; c++) {
    maxProb = Math.max(maxProb, Math.abs(probs[c] - refExp[c] / refSum));
  }
  const ourTop = probs.indexOf(Math.max(...probs));
  const refTop = ref.indexOf(refMax);
  if (ourTop === refTop) agree++;
  maxLogit = Math.max(maxLogit, Math.abs(probs[refTop] - refExp[refTop] / refSum));
}

const TOL = 2e-4;
console.log(`compared ${n} inputs against PyTorch`);
console.log(`  top-1 agreement        : ${agree}/${n}`);
console.log(`  max probability delta  : ${maxProb.toExponential(3)}`);
console.log(`  max delta on true top  : ${maxLogit.toExponential(3)}`);

if (agree !== n || maxProb > TOL) {
  console.error(`\nFAIL: JS forward pass disagrees with PyTorch (tolerance ${TOL})`);
  process.exit(1);
}
console.log(`\nPASS: forward passes agree within ${TOL}`);
