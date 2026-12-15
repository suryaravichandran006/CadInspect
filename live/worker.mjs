import { gpu } from './gpu.mjs'
import { rectifier } from './rectify.mjs'
import { Pipeline } from './pipeline.mjs'
import { neural } from './neural.mjs'
let pipeline, network, canvas, ctx, rectify
self.onmessage = async ({ data }) => {
  try {
    if (data.pack) {
      pipeline = new Pipeline(data.pack)
      rectify = rectifier(data.pack)
      canvas = new OffscreenCanvas(...data.pack.size)
      ctx = canvas.getContext('2d', { willReadFrequently: true })
      if (!ctx) throw Error('Canvas unavailable')
      network = data.gpu ? gpu() : data.weights ? await neural(data.weights) : null
      self.postMessage({ ready: true, anchors: pipeline.mapper.anchors.length })
      return
    }
    if (data.capture) {
      self.postMessage({ capture: pipeline.mapper.capture.serialize() })
      return
    }
    if (data.export) {
      self.postMessage({ ply: pipeline.mapper.ply() })
      return
    }
    const start = performance.now()
    try {
      ctx.drawImage(data.frame, 0, 0, canvas.width, canvas.height)
    } finally {
      data.frame.close()
    }
    const image = ctx.getImageData(0, 0, canvas.width, canvas.height)
    if (rectify) {
      rectify(image.data)
      if (network) ctx.putImageData(image, 0, 0)
    }
    const detections = network ? await network.run(canvas) : null
    const result = pipeline.process(image.data, data.time, detections, data.cloud)
    const backend = network?.backend ?? (pipeline.lut ? 'Classifier' : 'Geometry')
    self.postMessage(
      { ...result, image, backend, time: data.time, ms: performance.now() - start },
      [image.data.buffer, ...result.instances.map((o) => o.pixels.buffer)],
    )
  } catch (e) {
    self.postMessage({ error: e.message })
  }
}
