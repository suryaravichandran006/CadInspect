// Inverse resampling table for the same Brown-Conrady model as enrol.py.
export function rectifier({ K: [fx, fy, cx, cy], size: [w, h], distortion: d }) {
  if (!d) return null
  if (d.length !== 5 || !d.every(Number.isFinite)) throw Error('Invalid distortion')
  if (!d.some(Boolean)) return null
  const [k1, k2, p1, p2, k3] = d
  const indices = new Int32Array(w * h).fill(-1),
    weights = new Float32Array(w * h * 2)
  for (let i = 0; i < w * h; i++) {
    const x = ((i % w) - cx) / fx,
      y = (Math.floor(i / w) - cy) / fy,
      r = x * x + y * y
    const a = 1 + r * (k1 + r * (k2 + r * k3))
    const u = fx * (x * a + 2 * p1 * x * y + p2 * (r + 2 * x * x)) + cx
    const v = fy * (y * a + p1 * (r + 2 * y * y) + 2 * p2 * x * y) + cy
    if (u >= 0 && u < w - 1 && v >= 0 && v < h - 1) {
      indices[i] = 4 * (Math.floor(v) * w + Math.floor(u))
      weights[2 * i] = u % 1
      weights[2 * i + 1] = v % 1
    }
  }
  const copy = new Uint8ClampedArray(w * h * 4)
  return (pixels) => {
    copy.set(pixels)
    for (let i = 0; i < w * h; i++) {
      const j = indices[i],
        a = weights[i * 2],
        b = weights[i * 2 + 1]
      for (let c = 0; c < 3; c++) {
        const p = j + c,
          q = p + w * 4
        pixels[4 * i + c] =
          j < 0
            ? 0
            : (1 - b) * ((1 - a) * copy[p] + a * copy[p + 4]) +
              b * ((1 - a) * copy[q] + a * copy[q + 4])
      }
    }
  }
}
