import test from 'node:test'
import assert from 'node:assert/strict'
import { Mapper } from '../map.mjs'
import { triangulate, project } from '../geometry.mjs'
import { fixture } from './scene.mjs'
const { pack, frame } = fixture()
const { K, T } = pack
test('depth needs parallax and consistent rays', () => {
  const p = [32, -42, 10],
    B = { ...T, t: [40, 0, 500] },
    a = project(K, T, p),
    b = project(K, B, p)
  assert.equal(triangulate(K, T, T, a, a), null)
  assert.equal(triangulate(K, T, B, a, [b[0], b[1] + 20]), null)
  assert.ok(triangulate(K, T, B, a, b).every((x, i) => Math.abs(x - p[i]) < 1e-6))
})
test('image to pose, baseline, loss and relocalization', () => {
  const m = new Mapper(pack)
  assert.ok(m.step(frame(0)))
  assert.ok(m.step(frame(48)))
  assert.ok(Math.abs(m.last.t[0] - 48) < 1)
  assert.ok(m.cloud.size > 25)
  assert.equal(m.step(new Uint8Array(320 * 240)), null)
  assert.equal(m.state, 'Lost')
  assert.ok(m.step(frame(-16)))
  assert.equal(m.state, 'Registered')
  assert.match(m.ply(), /element vertex [1-9]/)
})
test('voxel averages independent estimates and rejects background', () => {
  const m = new Mapper(pack)
  for (const x of [0, 1, 2000]) m.fuse([x, 0, 0], [])
  assert.equal(m.cloud.size, 1)
  assert.equal([...m.cloud.values()][0].p[0], 0.5)
})

test('withhold pose when two instance masks split the support evenly', () => {
  const mapper = new Mapper(pack)
  const labels = Uint8Array.from({ length: 320 * 240 }, (_, i) => (i % 320 < 160 ? 1 : 2))
  assert.equal(mapper.step(frame(0), labels), null)
})
