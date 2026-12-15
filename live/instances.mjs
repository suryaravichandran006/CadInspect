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
export class Tracker {
  next = 1
  tracks = []
  update(objects, time) {
    const available = this.tracks.filter((t) => time >= t.time && time - t.time < 750)
    const pairs = []
    for (const t of available) {
      const dt = time - t.time
      const pred = t.box.map((x, i) => x + dt * t.v[i % 2])
      for (const obj of objects) {
        if (obj.cls !== t.cls) continue
        const score = iou(pred, obj.box)
        if (score > 0.15) pairs.push({ t, obj, score })
      }
    }
    const used = new Set()
    for (const { t, obj } of pairs.sort((a, b) => b.score - a.score)) {
      if (used.has(t) || obj.id) continue
      used.add(t)
      obj.id = t.id
      t.v = t.v.map(
        (v, i) =>
          0.35 * v +
          (0.65 * (obj.box[i] + obj.box[i + 2] - t.box[i] - t.box[i + 2])) /
            (2 * Math.max(1, time - t.time)),
      )
      t.box = obj.box
      t.time = time
    }
    for (const o of objects)
      if (!o.id) {
        o.id = this.next++
        available.push({ id: o.id, cls: o.cls, box: o.box, time, v: [0, 0] })
      }
    this.tracks = available.sort((a, b) => b.time - a.time).slice(0, 96)
    return objects
  }
}
