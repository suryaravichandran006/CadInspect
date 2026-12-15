import test from 'node:test'
import assert from 'node:assert/strict'
import { localize, project, center } from '../geometry.mjs'
export const K = [480, 475, 240, 180],
  seed = {
    R: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ],
    t: [0, 0, 500],
  }
const a = 0.14,
  c = Math.cos(a),
  s = Math.sin(a)
const truth = {
  R: [
    [c, 0, s],
    [0, 1, 0],
    [-s, 0, c],
  ],
  t: [25, -12, 510],
}
const points = Array.from({ length: 60 }, (_, i) => [
  ((i % 10) - 5) * 20,
  (Math.floor(i / 10) - 3) * 18,
  (i % 7) * 5,
])
test('PnP with 30% false matches', () => {
  const obs = points.map((p, i) => ({ p, uv: i % 10 < 3 ? [50, i] : project(K, truth, p) }))
  const r = localize(K, seed, obs)
  assert.equal(r.inliers.length, 42)
  assert.ok(Math.hypot(...center(r.T).map((x, i) => x - center(truth)[i])) < 1e-4)
})
test('reject lost, collapsed and behind-camera data', () => {
  assert.equal(project(K, seed, [0, 0, -600]), null)
  assert.equal(localize(K, seed, []), null)
  assert.equal(
    localize(
      K,
      seed,
      points.map((p) => ({ p, uv: [5, 5] })),
    ),
    null,
  )
})

import { rectifier } from '../rectify.mjs'
test('radial distortion resamples away from optical centre', () => {
  const image = Uint8ClampedArray.from(
    { length: 11 * 11 * 4 },
    (_, i) => (Math.floor(i / 4) % 11) * 20,
  )
  const warp = rectifier({ K: [4, 4, 5, 5], size: [11, 11], distortion: [1, 0, 0, 0, 0] })
  warp(image)
  assert.equal(image[4 * (55 + 5)], 100)
  assert.equal(image[4 * (55 + 7)], 150)
  assert.equal(image[0], 0)
})
