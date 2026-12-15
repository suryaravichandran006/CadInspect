import { openSync, readSync, readFileSync, closeSync, writeFileSync } from 'node:fs'
import { Pipeline } from './pipeline.mjs'
import assert from 'node:assert/strict'
const dir = process.argv[2]
const read = (name) => JSON.parse(readFileSync(dir + '/' + name + '.json', 'utf8'))
const pack = read('pack'),
  truth = read('truth')
const [w, h] = pack.size,
  area = w * h
const fd = openSync(dir + '/' + (process.argv[3] ?? 'frames.bin'), 'r')
const buf = Buffer.alloc(area * 5)
const pipeline = new Pipeline(pack)
const latencies = [],
  angles = [],
  translations = [],
  ious = [],
  conditions = {}
let previous,
  switches = 0,
  firstRecovery = null
const summarize = (values) => {
  if (!values.length) return null
  values.sort((a, b) => a - b)
  return {
    n: values.length,
    p50: values[Math.ceil(values.length * 0.5) - 1],
    p95: values[Math.ceil(values.length * 0.95) - 1],
  }
}
for (const [i, actual] of truth.entries()) {
  assert.equal(readSync(fd, buf), buf.length)
  const start = performance.now()
  const result = pipeline.process(buf.subarray(0, 4 * area), (i * 1000) / 12)
  latencies.push(performance.now() - start)
  const bucket = (conditions[actual.state] ??= { frames: 0, poses: 0 })
  bucket.frames++
  if (result.T) {
    bucket.poses++
    if (i > 26 && firstRecovery === null) firstRecovery = i
    const { R, t } = result.T
    const trace = R.flat().reduce((sum, x, j) => sum + x * actual.R.flat()[j], 0)
    angles.push((Math.acos(Math.max(-1, Math.min(1, (trace - 1) / 2))) * 180) / Math.PI)
    translations.push(Math.hypot(...t.map((x, j) => x - actual.t[j])))
  }
  if (actual.state !== 'occluded') {
    const id = result.instances[0]?.id
    if (previous && id && id !== previous) switches++
    previous = id
    let intersection = 0,
      union = 0
    for (let j = 0; j < area; j++) {
      const fg = buf[area * 4 + j] > 0,
        mask = pipeline.mask[j] > 0
      if (fg && mask) intersection++
      if (fg || mask) union++
    }
    ious.push(intersection / union)
  }
}
closeSync(fd)
if (process.argv[4]) writeFileSync(process.argv[4], pipeline.mapper.capture.serialize())
const errors = [...pipeline.mapper.cloud.values()].map(({ p: [x, y, z] }) =>
  Math.min(
    Math.hypot(Math.max(Math.abs(x) - 175, 0), Math.max(Math.abs(y) - 120, 0), z),
    Math.hypot(Math.max(-50 - x, x - 95, 0), Math.max(-55 - y, y - 65, 0), z + 38),
  ),
)
const total = latencies.reduce((a, b) => a + b)
console.log(
  JSON.stringify(
    {
      source: process.argv[3] ?? 'frames.bin',
      node: process.version,
      arch: process.arch,
      conditions,
      firstRecovery,
      workerCoreMs: summarize(latencies),
      computeFps: (truth.length * 1000) / total,
      peakProcessMiB: process.resourceUsage().maxRSS / 1024,
      rotationDeg: summarize(angles),
      translationMm: summarize(translations),
      pointSurfaceMm: summarize(errors),
      meanForegroundIoU: ious.reduce((a, b) => a + b) / ious.length,
      switches,
    },
    null,
    2,
  ),
)
assert.equal(conditions.occluded.poses, 0)
assert.ok(conditions.visible.poses >= 0.8 * conditions.visible.frames)
assert.ok(firstRecovery !== null && firstRecovery < 30)
assert.ok(errors.length > 50 && summarize(errors).p50 < 10)
assert.ok(summarize(translations).p95 < 5 && summarize(angles).p95 < 3)
