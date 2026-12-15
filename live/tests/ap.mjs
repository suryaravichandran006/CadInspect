import { readFileSync } from 'node:fs'
import { interiors } from '../interiors.mjs'
const data = readFileSync(process.argv[2]),
  size = 160,
  n = size ** 2
const results = [],
  counts = []
for (let i = 0; i < data.length; i += 9 * n) {
  const labels = data.subarray(i, i + n)
  const truth = new Map()
  for (const id of labels) if (id) truth.set(id, (truth.get(id) ?? 0) + 1)
  for (const [id, count] of truth) if (count < 32) truth.delete(id)
  counts.push(truth.size)
  for (const { score, pixels } of interiors(
    new Float32Array(data.buffer, data.byteOffset + i + n, 2 * n),
    size,
    size,
  )) {
    const overlap = new Map()
    for (const j of pixels) overlap.set(labels[j], (overlap.get(labels[j]) ?? 0) + 1)
    const matches = [...truth]
      .map(([id, area]) => {
        const a = overlap.get(id) ?? 0
        return { id: i + id, iou: a / (area + pixels.length - a) }
      })
      .sort((a, b) => b.iou - a.iou)
    results.push({ score, matches })
  }
}
results.sort((a, b) => b.score - a.score)
const total = counts.reduce((x, y) => x + y, 0)
function ap(threshold) {
  const used = new Set(),
    curve = []
  for (const { matches } of results) {
    const hit = matches.find((m) => m.iou >= threshold && !used.has(m.id))
    if (hit) used.add(hit.id)
    curve.push([used.size / total, used.size / (curve.length + 1)])
  }
  let sum = 0
  for (let i = 0; i <= 100; i++)
    sum += Math.max(0, ...curve.filter((p) => p[0] >= i / 100).map((p) => p[1]))
  return sum / 101
}
console.log(
  JSON.stringify({
    images: counts.length,
    instances: total,
    predictions: results.length,
    AP50: ap(0.5),
    AP: Array.from({ length: 10 }, (_, i) => ap((50 + i * 5) / 100)).reduce((a, b) => a + b) / 10,
  }),
)
