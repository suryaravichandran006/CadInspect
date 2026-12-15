import { fixture } from './scene.mjs'
import test from 'node:test'
import assert from 'node:assert/strict'

test('worker contract with transferable buffers and in-memory canvas substitute', async () => {
  const { pack, frame } = fixture()
  let response
  globalThis.self = {
    postMessage(data, transfer) {
      response = structuredClone(data, { transfer })
    },
  }
  globalThis.OffscreenCanvas = class {
    constructor(width, height) {
      Object.assign(this, { width, height })
    }
    getContext() {
      return this
    }
    drawImage(bitmap) {
      this.data = bitmap.data
    }
    getImageData() {
      return { data: this.data }
    }
  }
  await import('../worker.mjs')
  await self.onmessage({ data: { pack } })
  assert.ok(response.ready)
  for (const offset of [0, 48]) {
    const values = frame(offset)
    const data = Uint8ClampedArray.from({ length: values.length * 4 }, (_, i) => values[i >> 2])
    await self.onmessage({ data: { frame: { data, close() {} }, time: offset, cloud: true } })
    assert.equal(response.state, 'Registered')
    assert.equal(data.byteLength, 0)
  }
  assert.ok(response.count > 0)
  await self.onmessage({ data: { export: true } })
  assert.match(response.ply, /end_header/)
})
