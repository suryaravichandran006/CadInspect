import { Surface } from '../render.mjs'
import { fixture } from './scene.mjs'
import test from 'node:test'
import assert from 'node:assert/strict'
test('self occlusion independent of face order and target mask clipping', () => {
  const { pack } = fixture()
  pack.vertices.push(...pack.vertices.map(([x, y]) => [x, y, -100]))
  pack.faces.push([4, 5, 6], [6, 7, 4])
  const a = new Surface(pack),
    img = new Uint8ClampedArray(320 * 240 * 4)
  for (let i = 0; i < 2; i++) {
    a.render(img, pack.T, { pixels: [1000], id: 1 }, 0.5)
    assert.ok(Math.abs(a.inverse[1000] - 1 / 400) < 1e-7)
    assert.ok(img[4001] > 0)
    assert.equal(img[4005], 0)
    pack.faces.reverse()
  }
  a.render(img, null)
  assert.equal(a.previous, null)
})
test('small jitter is damped and a new target starts without history', () => {
  const { pack } = fixture(),
    a = new Surface(pack)
  a.stabilize(pack.T, 1)
  const next = { ...pack.T, t: [1, 0, 500] }
  assert.ok(a.stabilize(next, 1).t[0] < 1)
  assert.equal(a.stabilize(next, 2).t[0], 1)
})
