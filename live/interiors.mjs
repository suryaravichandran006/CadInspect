// Separate instance interiors first, then recover boundaries by a multi-source flood.
export function interiors(values, w, h, size = 160) {
  const area = size * size
  if (values.length !== 2 * area) throw Error('Invalid fixture output')
  const ids = new Int32Array(area),
    queue = new Int32Array(area)
  function neighbours(i, visit) {
    if (i % size) visit(i - 1)
    if (i % size < size - 1) visit(i + 1)
    if (i >= size) visit(i - size)
    if (i < area - size) visit(i + size)
  }
  let n = 0,
    serial = 0
  for (let i = 0; i < area; i++) {
    if (ids[i] || values[area + i] < 0.65 || values[i] < 0.5) continue
    const start = n
    ids[i] = ++serial
    queue[n++] = i
    for (let j = start; j < n; j++)
      neighbours(queue[j], (k) => {
        if (!ids[k] && values[area + k] >= 0.65 && values[k] >= 0.5) {
          ids[k] = serial
          queue[n++] = k
        }
      })
    if (n - start < 8) {
      for (let j = start; j < n; j++) ids[queue[j]] = -1
      n = start
    }
  }
  for (let j = 0; j < n; j++)
    neighbours(queue[j], (k) => {
      if (ids[k] <= 0 && values[k] >= 0.5) {
        ids[k] = ids[queue[j]]
        queue[n++] = k
      }
    })
  const groups = new Map()
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = Math.floor(((y + 0.5) * size) / h) * size + Math.floor(((x + 0.5) * size) / w)
      const label = ids[i]
      if (label <= 0) continue
      if (!groups.has(label)) groups.set(label, { pixels: [], box: [w, h, 0, 0], cls: 0, score: 0 })
      const o = groups.get(label),
        b = o.box
      o.pixels.push(y * w + x)
      o.score += values[i]
      b[0] = Math.min(x, b[0])
      b[1] = Math.min(y, b[1])
      b[2] = Math.max(x + 1, b[2])
      b[3] = Math.max(y + 1, b[3])
    }
  return [...groups.values()]
    .filter((o) => o.pixels.length >= 32)
    .sort((a, b) => b.pixels.length - a.pixels.length)
    .slice(0, 24)
    .map((o) => ({ ...o, pixels: Int32Array.from(o.pixels), score: o.score / o.pixels.length }))
}
