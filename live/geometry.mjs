// Row-major object-to-camera transforms. Millimetres, right/down/forward.
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const add = (a, b, s = 1) => a.map((v, i) => v + s * b[i])
const unit = (a) => a.map((x) => x / Math.hypot(...a))
export const rotate = (R, p) => R.map((row) => dot(row, p))
const transpose = (R) => R.map((_, i) => R.map((row) => row[i]))
const camera = (T, p) => add(rotate(T.R, p), T.t)
export const center = (T) =>
  rotate(
    transpose(T.R),
    T.t.map((x) => -x),
  )
export function project(K, T, p) {
  const [x, y, z] = camera(T, p)
  return z > 0.01 ? [(K[0] * x) / z + K[2], (K[1] * y) / z + K[3]] : null
}
export function residual(K, T, { p, uv }) {
  const q = project(K, T, p)
  return q ? Math.hypot(q[0] - uv[0], q[1] - uv[1]) : Infinity
}

// Pivoted 6x6 solve. Discard singular samples instead of regularizing a bad pose.
function solve(A) {
  for (let i = 0; i < 6; i++) {
    let k = i
    for (let j = i + 1; j < 6; j++) if (Math.abs(A[j][i]) > Math.abs(A[k][i])) k = j
    ;[A[i], A[k]] = [A[k], A[i]]
    const d = A[i][i]
    if (Math.abs(d) < 1e-10) return null
    for (let j = i; j <= 6; j++) A[i][j] /= d
    for (let r = 0; r < 6; r++)
      if (r !== i) {
        const f = A[r][i]
        for (let j = i; j <= 6; j++) A[r][j] -= f * A[i][j]
      }
  }
  return A.map((row) => row[6])
}
function increment(T, [a, b, c, ...v]) {
  const angle = Math.hypot(a, b, c)
  const s = angle ? Math.sin(angle) / angle : 1
  const h = angle > 1e-6 ? (1 - Math.cos(angle)) / (angle * angle) : 0.5
  const D = [
    [1 - h * (b * b + c * c), a * b * h - c * s, a * c * h + b * s],
    [a * b * h + c * s, 1 - h * (a * a + c * c), b * c * h - a * s],
    [a * c * h - b * s, b * c * h + a * s, 1 - h * (a * a + b * b)],
  ]
  return { R: D.map((row) => rotate(transpose(T.R), row)), t: add(rotate(D, T.t), v) }
}

// Iterative PnP with a left SE(3) update and analytic image Jacobians.
function refine(K, T, points) {
  for (let it = 0; it < 9; it++) {
    const A = Array.from({ length: 6 }, () => new Float64Array(7))
    for (const { p, uv } of points) {
      const [X, Y, z] = camera(T, p)
      if (!(z > 0.01)) return null
      const x = X / z,
        y = Y / z
      const rows = [
        [-x * y, 1 + x * x, -y, 1 / z, 0, -x / z, (uv[0] - K[2]) / K[0] - x],
        [-1 - y * y, x * y, x, 0, 1 / z, -y / z, (uv[1] - K[3]) / K[1] - y],
      ]
      for (const row of rows)
        for (let i = 0; i < 6; i++) for (let j = 0; j < 7; j++) A[i][j] += row[i] * row[j]
    }
    const d = solve(A)
    if (!d || !d.every(Number.isFinite)) return null
    T = increment(T, d)
    if (Math.hypot(...d) < 1e-5) break
  }
  return T
}

export function localize(K, seed, matches) {
  if (new Set(matches).size < 9) return null
  let state = 1977,
    best = [],
    cost = Infinity
  for (let i = 0; i < 72; i++) {
    const sample = new Set()
    while (sample.size < 6) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0
      sample.add(matches[Math.floor((state / 4294967296) * matches.length)])
    }
    const T = refine(K, seed, sample)
    if (!T) continue
    const good = matches.filter((m) => residual(K, T, m) < 3)
    const score = good.reduce((s, m) => s + residual(K, T, m) ** 2, 0)
    if (good.length > best.length || (good.length === best.length && score < cost)) {
      best = good
      cost = score
    }
    if (i >= 3 && best.length >= matches.length * 0.9) break
  }
  if (best.length < Math.max(9, matches.length * 0.38)) return null
  const T = refine(K, seed, best)
  if (!T) return null
  const inliers = matches.filter((m) => residual(K, T, m) < 3)
  if (inliers.length < 9) return null
  const span = (i) => {
    const a = inliers.map((m) => m.uv[i])
    return Math.max(...a) - Math.min(...a)
  }
  const rms = Math.sqrt(inliers.reduce((s, m) => s + residual(K, T, m) ** 2, 0) / inliers.length)
  return span(0) > 30 && span(1) > 25 && rms < 2.2 ? { T, inliers, rms } : null
}

export function backproject(K, T, [u, v], z) {
  const ray = [(u - K[2]) / K[0], (v - K[3]) / K[1], 1]
  return add(center(T), rotate(transpose(T.R), ray), z)
}
export function triangulate(K, A, B, from, uv) {
  const a = center(A),
    b = center(B),
    delta = add(b, a, -1)
  const r = unit(add(backproject(K, A, from, 1), a, -1))
  const s = unit(add(backproject(K, B, uv, 1), b, -1))
  const c = dot(r, s),
    denom = 1 - c * c
  if (denom < 0.0013) return null
  const t = (dot(delta, r) - c * dot(delta, s)) / denom
  const u = c * t - dot(delta, s)
  if (t <= 0 || u <= 0) return null
  const p = add(add(a, r, t), add(b, s, u)).map((x) => x * 0.5)
  return residual(K, A, { p, uv: from }) < 1.5 && residual(K, B, { p, uv }) < 1.5 ? p : null
}
