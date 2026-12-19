/* Inference for the sketch CNN: a plain forward pass over Float32Array.
 *
 * Training happens in PyTorch (tools/train.py) and the weights are exported as a
 * flat float32 blob plus a JSON description of the layers. Running them here by
 * hand -- rather than shipping TensorFlow.js or ONNX Runtime -- keeps the app at
 * zero frontend dependencies with no bundler and no WASM to vendor, which is
 * worth it for an architecture this small and this fixed.
 *
 * The obvious hazard with hand-written inference is a transposed weight matrix:
 * it doesn't crash, it just makes the model quietly stupid. tools/parity.py
 * guards against that by pushing fixed inputs through both implementations and
 * requiring the logits to agree, so a layout mistake fails a test instead of
 * being mistaken for a badly trained net.
 *
 * Tensor layout matches PyTorch throughout: activations are [channel][y][x]
 * row-major, conv weights are [out][in][ky][kx], linear weights are [out][in].
 * Batch normalisation is folded into the preceding convolution at export time,
 * so there is no BN layer to implement here.
 */

export class Net {
  constructor(spec, weights) {
    this.spec = spec;
    this.weights = weights;
    this.classes = spec.classes;

    for (const L of spec.layers) {
      if (L.w) L.W = weights.subarray(L.w.off, L.w.off + L.w.len);
      if (L.b) L.B = weights.subarray(L.b.off, L.b.off + L.b.len);
    }
    // Scratch buffers, sized once, so a prediction allocates nothing.
    this.bufs = [];
  }

  #buf(i, n) {
    if (!this.bufs[i] || this.bufs[i].length < n) this.bufs[i] = new Float32Array(n);
    return this.bufs[i];
  }

  /** input: Float32Array of 28*28 in [0,1] -> Float32Array of class probabilities */
  forward(input) {
    const [c0, h0, w0] = this.spec.input;
    let data = input, C = c0, H = h0, W = w0, slot = 0;

    for (const L of this.spec.layers) {
      switch (L.type) {
        case "conv": {
          const OC = L.out, K = L.k, P = L.pad;
          const OH = H + 2 * P - K + 1, OW = W + 2 * P - K + 1;
          const out = this.#buf(slot, OC * OH * OW);
          for (let oc = 0; oc < OC; oc++) {
            const wBase = oc * C * K * K;
            const oBase = oc * OH * OW;
            const bias = L.B[oc];
            for (let oy = 0; oy < OH; oy++) {
              for (let ox = 0; ox < OW; ox++) {
                let acc = bias;
                for (let ic = 0; ic < C; ic++) {
                  const iBase = ic * H * W;
                  const kBase = wBase + ic * K * K;
                  for (let ky = 0; ky < K; ky++) {
                    const iy = oy + ky - P;
                    if (iy < 0 || iy >= H) continue;
                    const rowBase = iBase + iy * W;
                    const kRow = kBase + ky * K;
                    for (let kx = 0; kx < K; kx++) {
                      const ix = ox + kx - P;
                      if (ix < 0 || ix >= W) continue;
                      acc += data[rowBase + ix] * L.W[kRow + kx];
                    }
                  }
                }
                out[oBase + oy * OW + ox] = acc;
              }
            }
          }
          data = out; C = OC; H = OH; W = OW; slot ^= 1;
          break;
        }
        case "relu": {
          for (let i = 0, n = C * H * W; i < n; i++) if (data[i] < 0) data[i] = 0;
          break;
        }
        case "maxpool": {
          const K = L.k;
          const OH = Math.floor(H / K), OW = Math.floor(W / K);
          const out = this.#buf(slot, C * OH * OW);
          for (let ch = 0; ch < C; ch++) {
            const iBase = ch * H * W, oBase = ch * OH * OW;
            for (let oy = 0; oy < OH; oy++) {
              for (let ox = 0; ox < OW; ox++) {
                let m = -Infinity;
                for (let ky = 0; ky < K; ky++) {
                  const row = iBase + (oy * K + ky) * W + ox * K;
                  for (let kx = 0; kx < K; kx++) {
                    const v = data[row + kx];
                    if (v > m) m = v;
                  }
                }
                out[oBase + oy * OW + ox] = m;
              }
            }
          }
          data = out; H = OH; W = OW; slot ^= 1;
          break;
        }
        case "flatten": {
          // Activations are already [c][y][x] row-major, which is exactly what
          // torch.flatten produces, so this only changes the declared shape.
          C = C * H * W; H = 1; W = 1;
          break;
        }
        case "dense": {
          const out = this.#buf(slot, L.out);
          for (let o = 0; o < L.out; o++) {
            const row = o * L.in;
            let acc = L.B[o];
            for (let i = 0; i < L.in; i++) acc += data[i] * L.W[row + i];
            out[o] = acc;
          }
          data = out; C = L.out; H = 1; W = 1; slot ^= 1;
          break;
        }
        default:
          throw new Error(`unknown layer type: ${L.type}`);
      }
    }

    return softmax(data.subarray(0, C));
  }

  /** Class probabilities sorted high to low. */
  predict(input) {
    const p = this.forward(input);
    return this.classes
      .map((label, i) => ({ label, p: p[i] }))
      .sort((a, b) => b.p - a.p);
  }
}

export function softmax(v) {
  let max = -Infinity;
  for (const x of v) if (x > max) max = x;
  const out = new Float32Array(v.length);
  let sum = 0;
  for (let i = 0; i < v.length; i++) {
    out[i] = Math.exp(v[i] - max);
    sum += out[i];
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

/** Load spec + weights from the bundled model directory. */
export async function loadNet(dir = "./models") {
  const spec = await (await fetch(`${dir}/model.json`)).json();
  const blob = await (await fetch(`${dir}/model.bin`)).arrayBuffer();
  const weights = new Float32Array(blob);
  if (weights.length !== spec.paramCount) {
    throw new Error(
      `weights file has ${weights.length} floats, spec expects ${spec.paramCount}`,
    );
  }
  return new Net(spec, weights);
}
