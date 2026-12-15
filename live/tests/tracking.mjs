import { readFileSync } from 'node:fs'
import { Tracker, assign } from '../instances.mjs'
import { interiors } from '../interiors.mjs'
import assert from 'node:assert/strict'
const bytes = readFileSync(process.argv[2]),
  n = 160 * 160
const tracker = new Tracker(),
  last = new Map(),
  trajectory = new Map()
let fp = 0,
  fn = 0,
  gt = 0,
  switches = 0,
  frames = 0,
  outputs = 0
for (let offset = 0; offset < bytes.length; offset += 13 * n) {
  const labels = bytes.subarray(offset, offset + n)
  const rgba = bytes.subarray(offset + n, offset + 5 * n)
  const planes = new Float32Array(bytes.buffer, bytes.byteOffset + offset + 5 * n, n * 2)
  const obs = tracker.update(interiors(planes, 160, 160), (frames++ * 1000) / 15, rgba)
  const groups = new Map()
  for (const label of labels) if (label) groups.set(label, (groups.get(label) ?? 0) + 1)
  const truth = [...groups].filter(([, area]) => area >= 32)
  const costs = truth.map(([id, area]) =>
    obs.map((o) => {
      let overlap = 0
      for (const i of o.pixels) if (labels[i] === id) overlap++
      return 1 - overlap / (area + o.pixels.length - overlap)
    }),
  )
  const matched = assign(costs, 0.500001)
  gt += truth.length
  outputs += obs.length
  fp += obs.length - matched.filter((j) => j >= 0).length
  matched.forEach((j, k) => {
    if (j < 0) {
      fn++
      return
    }
    const id = truth[k][0],
      track = obs[j].id
    if (last.has(id) && last.get(id) !== track) {
      switches++
      console.error('ID switch', frames, id, last.get(id), track)
    }
    last.set(id, track)
    if (!trajectory.has(id)) trajectory.set(id, new Map())
    const hits = trajectory.get(id)
    hits.set(track, (hits.get(track) ?? 0) + 1)
  })
}
const totals = [...trajectory.values()].map((row) =>
  Array.from({ length: tracker.next - 1 }, (_, i) => row.get(i + 1) ?? 0),
)
const ids = assign(
  totals.map((row) => row.map((x) => -x)),
  0,
)
const correct = ids.reduce((s, id, k) => s + (totals[k][id] ?? 0), 0)
const result = {
  frames,
  gt,
  outputs,
  fp,
  fn,
  switches,
  MOTA: 1 - (fp + fn + switches) / gt,
  globalIdentityF1: (2 * correct) / (gt + outputs),
}
console.log(JSON.stringify(result, null, 2))
assert.equal(frames, 120)
assert.ok(result.MOTA > 0.5 && result.globalIdentityF1 > 0.5)
