import { rotate, dot } from './geometry.mjs'

const cross = ([a, b, c], [x, y, z]) => [b * z - c * y, c * x - a * z, a * y - b * x]
const normalize = (v) => {
  const n = Math.hypot(...v)
  return v.map((x) => x / n)
}
const delta = (a, b) => a.map((x, i) => x - b[i])

// Inverse-depth triangle rasterizer. Use only a target's measured visible pixels.
export class Surface {
  constructor(pack) {
    this.pack = pack
    const [w, h] = pack.size
    this.inverse = new Float32Array(w * h)
    this.light = new Uint8Array(w * h)
    this.allowed = new Uint8Array(w * h)
  }
  reset() {
    this.previous = null
  }
  stabilize(T, id) {
    const prev = this.previous
    this.previous = { T, id }
    if (!prev || prev.id !== id) return T
    const K = this.pack.K
    const motion = (Math.hypot(...delta(T.t, prev.T.t)) * K[0]) / T.t[2]
    const rotation = Math.hypot(...delta(T.R.flat(), prev.T.R.flat()))
    const lag = 0.55 * Math.exp(-motion / 2 - rotation / 0.012)
    if (lag < 0.03) return T
    const mix = (a, b) => a.map((x, i) => x + lag * (b[i] - x))
    const x = normalize(mix(T.R[0], prev.T.R[0]))
    const z = normalize(cross(x, mix(T.R[1], prev.T.R[1])))
    const result = { R: [x, cross(z, x), z], t: mix(T.t, prev.T.t) }
    this.previous.T = result
    return result
  }
  render(pixels, pose, target, opacity) {
    if (!pose) {
      this.reset()
      return
    }
    const {
      K,
      size: [w, h],
      vertices,
      faces,
    } = this.pack
    const T = this.stabilize(pose, target?.id)
    const { inverse, light, allowed } = this
    inverse.fill(0)
    if (target) {
      allowed.fill(0)
      for (const i of target.pixels) allowed[i] = 1
    }
    const xyz = vertices.map((p) => rotate(T.R, p).map((x, i) => x + T.t[i]))
    const uv = xyz.map(([x, y, z]) => [(K[0] * x) / z + K[2], (K[1] * y) / z + K[3], 1 / z])
    for (const [i, j, k] of faces) {
      const [ax, ay, az] = uv[i],
        [bx, by, bz] = uv[j],
        [cx, cy, cz] = uv[k]
      if (!(az > 0 && bz > 0 && cz > 0)) continue
      const det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
      if (Math.abs(det) < 1e-5) continue
      const left = Math.max(0, Math.ceil(Math.min(ax, bx, cx))),
        right = Math.min(w - 1, Math.floor(Math.max(ax, bx, cx)))
      const top = Math.max(0, Math.ceil(Math.min(ay, by, cy))),
        bottom = Math.min(h - 1, Math.floor(Math.max(ay, by, cy)))
      const normal = normalize(cross(delta(xyz[j], xyz[i]), delta(xyz[k], xyz[i])))
      const shade = 105 + 145 * Math.abs(dot(normal, [-0.36, -0.48, -0.8]))
      for (let y = top; y <= bottom; y++)
        for (let x = left; x <= right; x++) {
          const q = y * w + x
          if (target && !allowed[q]) continue
          const a = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / det
          const b = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / det
          const c = 1 - a - b
          if (a < -1e-6 || b < -1e-6 || c < -1e-6) continue
          const depth = a * az + b * bz + c * cz
          if (depth > inverse[q]) {
            inverse[q] = depth
            light[q] = shade
          }
        }
    }
    for (let i = 0; i < inverse.length; i++)
      if (inverse[i]) {
        const edge = !inverse[i - 1] || !inverse[i + 1] || !inverse[i - w] || !inverse[i + w]
        const a = edge ? Math.min(1, opacity * 2) : opacity
        const level = light[i],
          j = i * 4
        pixels[j] = pixels[j] * (1 - a) + a * 0.2 * level
        pixels[j + 1] = pixels[j + 1] * (1 - a) + a * level
        pixels[j + 2] = pixels[j + 2] * (1 - a) + a * 0.87 * level
      }
  }
}
