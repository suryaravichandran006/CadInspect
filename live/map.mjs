import { Keyframes } from './keyframes.mjs'
import { features, match, refinePatch } from './features.mjs'
import { backproject, center, localize, triangulate } from './geometry.mjs'

const decode = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0))
const dist = (a, b) => Math.hypot(...a.map((x, i) => x - b[i]))
function vector(v, n = 3) {
  return Array.isArray(v) && v.length === n && v.every(Number.isFinite)
}
export class Mapper {
  constructor(pack) {
    const { K, T, size, vertices, faces } = pack
    if (
      pack.version !== 1 ||
      !vector(size, 2) ||
      !size.every((x) => Number.isInteger(x) && x >= 48 && x <= 640) ||
      !vector(K, 4) ||
      Math.min(K[0], K[1]) <= 0 ||
      !vector(T.t) ||
      T.R.length !== 3 ||
      !T.R.every((r) => vector(r)) ||
      !vertices.length ||
      vertices.length > 75000 ||
      !vertices.every((p) => vector(p)) ||
      !faces.length ||
      faces.length > 25000 ||
      !faces.every((f) => vector(f) && f.every((i) => Number.isInteger(i) && vertices[i]))
    )
      throw Error('Invalid calibration or mesh')
    this.capture = new Keyframes(pack)
    const [w, h] = size
    if ((pack.views?.length ?? 0) > 5) throw Error('Too many reference views')
    this.views = [pack, ...(pack.views ?? [])].map((view) => {
      const gray = decode(view.gray),
        z = new Float32Array(decode(view.depth).buffer)
      if (
        gray.length !== w * h ||
        z.length !== w * h ||
        !vector(view.T.t) ||
        view.T.R.length !== 3 ||
        !view.T.R.every((row) => vector(row))
      )
        throw Error('Invalid reference view')
      const anchors = []
      for (const f of features(gray, w, h)) {
        const [u, v] = f.uv,
          i = v * w + u
        if (
          z[i] > 0 &&
          [-2, 2, -2 * w, 2 * w].every((j) => Math.abs(z[i + j] - z[i]) < 0.025 * z[i])
        )
          anchors.push({ ...f, p: backproject(K, view.T, f.uv, z[i]) })
      }
      if (anchors.length < 12) throw Error('Too few textured CAD surface points')
      return { anchors, T: view.T }
    })
    this.anchors = this.views[0].anchors
    this.pack = pack
    ;[this.min, this.max] = this.capture.bounds
    this.voxel = Math.max(0.1, dist(this.min, this.max) / 180)
    this.cloud = new Map()
    this.state = 'Searching'
  }
  fuse(p, d) {
    if (
      !p ||
      p.some((x, i) => x < this.min[i] - 5 * this.voxel || x > this.max[i] + 5 * this.voxel)
    )
      return
    const key = p.map((x) => Math.floor(x / this.voxel)).join(',')
    const old = this.cloud.get(key)
    if (old) {
      old.n++
      old.p = p.map((x, i) => old.p[i] + (x - old.p[i]) / old.n)
    } else if (this.cloud.size < 12000) this.cloud.set(key, { p, d, n: 1 })
  }
  step(gray, mask = null) {
    const { K, size } = this.pack
    const current = features(gray, ...size)
    const label = (f) => mask[f.uv[1] * size[0] + f.uv[0]]
    let visible = mask ? current.filter(label) : current
    const candidates = this.views
      .map((view) => localize(K, view.T, match(view.anchors, visible)))
      .filter(Boolean)
      .sort((a, b) => b.inliers.length - a.inliers.length || a.rms - b.rms)
    let pose = candidates[0] ?? null
    const ambiguous = candidates
      .slice(1)
      .some(
        (alt) =>
          alt.inliers.length > 0.77 * pose.inliers.length &&
          (dist(center(alt.T), center(pose.T)) > 0.1 * pose.T.t[2] ||
            dist(alt.T.R.flat(), pose.T.R.flat()) > 0.35),
      )
    if (ambiguous) pose = null
    let state = 'Registered'
    if (!pose && !ambiguous && this.last && this.age < 12) {
      const landmarks = [...this.cloud.values()].filter((m) => m.n >= 2).slice(-200)
      pose = localize(K, this.last, match([...this.previous, ...landmarks], visible))
      state = 'Relative'
    }
    // A pose must be supported by one instance, even when two masks touch.
    if (pose && mask) {
      const votes = new Map()
      for (const hit of pose.inliers) votes.set(label(hit), (votes.get(label(hit)) ?? 0) + 1)
      const [target, count] = [...votes].sort((a, b) => b[1] - a[1])[0]
      if (count < Math.max(9, 0.7 * pose.inliers.length)) pose = null
      else {
        visible = visible.filter((f) => label(f) === target)
        if (votes.size > 1)
          pose = localize(
            K,
            pose.T,
            pose.inliers.filter((f) => label(f) === target),
          )
        if (pose) pose.target = target
      }
    }
    if (!pose) {
      this.state = ambiguous ? 'Ambiguous' : 'Lost'
      this.last = this.key = null
      return null
    }
    this.age = state === 'Registered' ? 0 : this.age + 1
    this.state = state
    this.previous = pose.inliers
    this.last = pose.T
    // Only fuse independently anchored keyframes. Never backfill with CAD depth.
    if (state === 'Registered') {
      this.capture.observe(pose, gray, mask)
      if (this.key && dist(center(this.key.T), center(pose.T)) > 0.045 * pose.T.t[2]) {
        for (const { from, uv, d } of match(this.key.features, visible)) {
          const refined = refinePatch(this.key.gray, gray, size[0], from, uv)
          if (refined) this.fuse(triangulate(K, this.key.T, pose.T, from, refined), d)
        }
        if (++this.key.uses >= 3) this.key = null
      }
      this.key ??= { T: pose.T, features: visible, uses: 0, gray: gray.slice() }
    }
    return pose
  }
  ply() {
    const rows = [...this.cloud.values()].map((m) => m.p.join(' '))
    return [
      'ply',
      'format ascii 1.0',
      'comment CAD frame mm',
      'element vertex ' + rows.length,
      'property float x',
      'property float y',
      'property float z',
      'end_header',
      ...rows,
      '',
    ].join('\n')
  }
}
