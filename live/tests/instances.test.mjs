import test from 'node:test'
import assert from 'node:assert/strict'
import { classify, Tracker } from '../instances.mjs'
import { decode } from '../neural.mjs'
test('two masks, brightness change, short occlusion and expiry', () => {
  const lut = new Uint8Array(4096)
  lut[63 * 64] = 255
  const tracker = new Tracker()
  function frame(x, t) {
    const a = new Uint8Array(80 * 40 * 4)
    for (const left of [x, 50])
      for (let y = 5; y < 20; y++)
        for (let u = left; u < left + 12; u++) a[(80 * y + u) * 4] = t ? 100 : 240
    return tracker.update(classify(a, 80, 40, lut), t)
  }
  const obs = frame(5, 0)
  assert.deepEqual(
    obs.map((x) => x.pixels.length),
    [180, 180],
  )
  tracker.update([], 60)
  assert.deepEqual(
    frame(7, 100).map((x) => x.id),
    [1, 2],
  )
  assert.deepEqual(
    frame(7, 980).map((x) => x.id),
    [3, 4],
  )
})
test('prototype logits, class-aware suppression and invalid shape', () => {
  const p = { dims: [1, 7, 21], data: new Float32Array(7 * 21), type: 'float32' }
  const m = { dims: [1, 1, 8, 8], data: new Float32Array(64).fill(1), type: 'float32' }
  for (let j = 0; j < 3; j++)
    [16, 16, 16, 16, j === 2 ? 0 : 0.9, j === 2 ? 0.8 : 0, 1].forEach(
      (v, i) => (p.data[i * 21 + j] = v),
    )
  assert.deepEqual(
    decode([p, m], 32, 32, 32).map((o) => o.pixels.length),
    [256, 256],
  )
  assert.throws(() => decode([m], 32, 32, 32))
})
