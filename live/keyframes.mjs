import { center } from './geometry.mjs'

function encode(bytes) {
  let result = ''
  for (let i = 0; i < bytes.length; i += 8192)
    result += String.fromCharCode(...bytes.subarray(i, i + 8192))
  return btoa(result)
}

// Keep only frames with measured absolute poses. Separate unmodified pixels from overlays.
export class Keyframes {
  frames = []
  constructor(pack) {
    this.size = pack.size
    this.K = pack.K
    this.bounds = [Math.min, Math.max].map((fn) =>
      [0, 1, 2].map((i) => pack.vertices.reduce((a, p) => fn(a, p[i]), pack.vertices[0][i])),
    )
  }
  observe(pose, gray, mask) {
    const { T, target } = pose,
      prev = this.frames.at(-1)
    if (prev) {
      const c = center(T),
        p = center(prev.T)
      if (Math.hypot(...c.map((x, i) => x - p[i])) < 0.033 * T.t[2]) return
    }
    const valid = mask ? mask.map((x) => Number(x === target)) : null
    const frame = { T, gray: gray.slice(), mask: valid }
    if (this.frames.length === 16) this.frames.splice(1, 1)
    this.frames.push(frame)
  }
  serialize() {
    return JSON.stringify({
      size: this.size,
      K: this.K,
      bounds: this.bounds,
      frames: this.frames.map((f) => ({
        T: f.T,
        gray: encode(f.gray),
        mask: f.mask ? encode(f.mask) : null,
      })),
    })
  }
}
