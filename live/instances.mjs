export function classify(rgba, w, h, lut) {
  const labels = new Uint8Array(w * h)
  for (let i = 0; i < labels.length; i++) {
    const r = rgba[4 * i],
      g = rgba[4 * i + 1],
      s = r + g + rgba[4 * i + 2] + 1
    labels[i] = s > 30 && lut[Math.floor((64 * r) / s) * 64 + Math.floor((64 * g) / s)] >= 180
  }
  const queue = new Int32Array(w * h),
    objects = []
  for (let i = 0; i < labels.length; i++) {
    if (!labels[i]) continue
    queue[0] = i
    labels[i] = 0
    let left = w,
      top = h,
      right = 0,
      bottom = 0,
      n = 1
    function visit(j) {
      if (labels[j]) {
        labels[j] = 0
        queue[n++] = j
      }
    }
    for (let head = 0; head < n; head++) {
      const j = queue[head],
        x = j % w,
        y = (j / w) | 0
      left = Math.min(left, x)
      top = Math.min(top, y)
      right = Math.max(right, x + 1)
      bottom = Math.max(bottom, y + 1)
      if (x) visit(j - 1)
      if (x < w - 1) visit(j + 1)
      visit(j - w)
      visit(j + w)
    }
    if (n >= Math.max(32, w * h * 0.001)) {
      objects.push({ pixels: queue.slice(0, n), box: [left, top, right, bottom], cls: 0 })
    }
  }
  return objects.sort((a, b) => b.pixels.length - a.pixels.length).slice(0, 24)
}

export function iou(a, b) {
  const overlap = (i) => Math.max(0, Math.min(a[i + 2], b[i + 2]) - Math.max(a[i], b[i]))
  const ab = overlap(0) * overlap(1)
  const area = (x) => (x[2] - x[0]) * (x[3] - x[1])
  return ab / (area(a) + area(b) - ab)
}
// Rectangular Hungarian assignment. Each observation gets a private unmatched option.
export function assign(costs, penalty = 0.72) {
  const n = costs.length
  if (!n) return []
  const tracks = costs[0].length,
    m = tracks + n
  const u = new Float64Array(n + 1),
    v = new Float64Array(m + 1)
  const p = new Int32Array(m + 1),
    way = new Int32Array(m + 1)
  for (let i = 1; i <= n; i++) {
    p[0] = i
    let j = 0
    const best = new Float64Array(m + 1).fill(Infinity),
      seen = new Uint8Array(m + 1)
    do {
      seen[j] = 1
      const row = p[j]
      let delta = Infinity,
        next = 0
      for (let k = 1; k <= m; k++)
        if (!seen[k]) {
          const cost = (k <= tracks ? costs[row - 1][k - 1] : penalty) - u[row] - v[k]
          if (cost < best[k]) {
            best[k] = cost
            way[k] = j
          }
          if (best[k] < delta) {
            delta = best[k]
            next = k
          }
        }
      for (let k = 0; k <= m; k++) {
        if (seen[k]) {
          u[p[k]] += delta
          v[k] -= delta
        } else best[k] -= delta
      }
      j = next
    } while (p[j])
    while (j) {
      const prev = way[j]
      p[j] = p[prev]
      j = prev
    }
  }
  const matches = Array(n).fill(-1)
  for (let k = 1; k <= tracks; k++)
    if (p[k] && costs[p[k] - 1][k - 1] < penalty) matches[p[k] - 1] = k - 1
  return matches
}

// Soft chromaticity histogram, invariant to multiplicative brightness.
function signature(pixels, rgba) {
  if (!rgba || !pixels?.length) return null
  const bins = new Float32Array(64)
  let n = 0
  for (let i = 0; i < pixels.length; i += Math.max(1, pixels.length >> 10)) {
    const j = pixels[i] * 4,
      r = rgba[j],
      g = rgba[j + 1],
      sum = r + g + rgba[j + 2]
    if (sum < 35) continue
    const a = (7 * r) / sum,
      b = (7 * g) / sum
    for (const x of [Math.floor(a), Math.floor(a) + 1])
      for (const y of [Math.floor(b), Math.floor(b) + 1])
        if (x < 8 && y < 8) bins[y * 8 + x] += (1 - Math.abs(a - x)) * (1 - Math.abs(b - y))
    n++
  }
  return n >= 12 ? bins.map((x) => x / n) : null
}
const area = (b) => (b[2] - b[0]) * (b[3] - b[1])
function cost(t, o, time, h) {
  if (t.cls !== o.cls) return Infinity
  const dt = time - t.time
  const pred = t.box.map((x, i) => x + Math.min(350, dt) * t.v[i % 2])
  const overlap = iou(pred, o.box)
  if (!t.hist || !h) return dt < 750 && overlap > 0.15 ? 0.7 * (1 - overlap) : Infinity
  let similarity = 0
  for (let j = 0; j < h.length; j++) similarity += Math.sqrt(t.hist[j] * h[j])
  const appearance = Math.sqrt(Math.max(0, 1 - similarity))
  const size = Math.abs(Math.log(area(o.box) / area(t.box)))
  const displacement =
    Math.hypot(...[0, 1].map((i) => (pred[i] + pred[i + 2] - o.box[i] - o.box[i + 2]) / 2)) /
    Math.sqrt(area(t.box))
  if (appearance > 0.59 || size > 1.6) return Infinity
  if (dt >= 750 || displacement > 2) {
    if (t.hits < 2 || appearance > 0.19 || size > 0.55 || displacement > 8) return Infinity
    return 0.42 + appearance + 0.08 * size + 0.01 * displacement
  }
  return 0.33 * (1 - overlap) + 0.55 * appearance + 0.1 * displacement + 0.08 * size
}

export class Tracker {
  next = 1
  tracks = []
  update(objects, time, rgba) {
    const pool = this.tracks.filter((t) => time >= t.time && time - t.time < (t.hist ? 4000 : 750))
    const hist = objects.map((o) => signature(o.pixels, rgba))
    const costs = objects.map((o, i) => pool.map((t) => cost(t, o, time, hist[i])))
    // Do not restore an old identity if multiple dormant tracks look equally plausible.
    for (const row of costs) {
      const best = Math.min(...row)
      if (row.filter((x) => x < best + 0.035).length > 1)
        for (let j = 0; j < row.length; j++) if (time - pool[j].time >= 750) row[j] = Infinity
    }
    const assignment = assign(costs)
    objects.forEach((o, i) => {
      const t = pool[assignment[i]],
        h = hist[i]
      if (!t) {
        o.id = this.next++
        pool.push({ id: o.id, cls: o.cls, box: o.box, time, v: [0, 0], hist: h, hits: 1 })
        return
      }
      o.id = t.id
      const dt = time - t.time
      t.v = t.v.map((v, k) =>
        dt >= 750
          ? 0
          : 0.35 * v +
            (0.65 * (o.box[k] + o.box[k + 2] - t.box[k] - t.box[k + 2])) / (2 * Math.max(1, dt)),
      )
      if (h && (!t.hist || costs[i][assignment[i]] < 0.4))
        t.hist = t.hist ? t.hist.map((x, j) => 0.85 * x + 0.15 * h[j]) : h
      t.time = time
      t.box = o.box
      t.hits++
    })
    this.tracks = pool.sort((a, b) => b.time - a.time).slice(0, 96)
    return objects
  }
}
