import { interiors } from './interiors.mjs'
import { iou } from './instances.mjs'

// Static raw YOLOv8-seg export: BCN box/class/coefficients and NCHW prototypes.
export function decode(outputs, w, h, size) {
  const pred = outputs.find((x) => x.dims.length === 3)
  const proto = outputs.find((x) => x.dims.length === 4)
  if (!pred || !proto) throw Error('Expected raw detection and prototype tensors')
  const [batch, channels, n] = pred.dims,
    [b, m, ph, pw] = proto.dims
  const classes = channels - m - 4
  if (
    batch !== 1 ||
    b !== 1 ||
    classes < 1 ||
    classes > 1024 ||
    n !== 21 * (size / 32) ** 2 ||
    ph !== size / 4 ||
    pw !== ph ||
    m > 128 ||
    pred.type !== 'float32' ||
    proto.type !== 'float32'
  )
    throw Error('Use static FP32 YOLOv8-seg, 320 px, without NMS')
  const scale = Math.min(size / w, size / h),
    dx = (size - w * scale) / 2,
    dy = (size - h * scale) / 2
  const pool = []
  for (let j = 0; j < n; j++) {
    const get = (i) => pred.data[i * n + j]
    let score = 0.5,
      cls = -1
    for (let k = 0; k < classes; k++)
      if (get(k + 4) > score) {
        score = get(k + 4)
        cls = k
      }
    if (cls < 0 || score > 1) continue
    const x = (get(0) - dx) / scale,
      y = (get(1) - dy) / scale
    const a = get(2) / (2 * scale),
      b = get(3) / (2 * scale)
    const box = [
      Math.max(0, Math.floor(x - a)),
      Math.max(0, Math.floor(y - b)),
      Math.min(w, Math.ceil(x + a)),
      Math.min(h, Math.ceil(y + b)),
    ]
    if (box[2] > box[0] && box[3] > box[1]) pool.push({ j, score, cls, box })
  }
  const objects = []
  for (const item of pool.sort((a, b) => b.score - a.score).slice(0, 100)) {
    if (objects.some((o) => o.cls === item.cls && iou(o.box, item.box) > 0.55)) continue
    const alpha = new Float32Array(ph * pw)
    for (let k = 0; k < m; k++) {
      const c = pred.data[(channels - m + k) * n + item.j]
      for (let i = 0; i < alpha.length; i++) alpha[i] += c * proto.data[k * alpha.length + i]
    }
    const [l, t, r, bottom] = item.box,
      pixels = []
    for (let v = t; v < bottom; v++)
      for (let u = l; u < r; u++) {
        const i =
          Math.floor((((v + 0.5) * scale + dy) * ph) / size) * pw +
          Math.floor((((u + 0.5) * scale + dx) * pw) / size)
        if (alpha[i] > 0) pixels.push(v * w + u)
      }
    if (pixels.length >= 32) objects.push({ ...item, pixels: Int32Array.from(pixels) })
    if (objects.length === 16) break
  }
  return objects
}

export async function neural(bytes) {
  const ort = await import('./vendor/ort.webgpu.min.mjs').catch(() => {
    throw Error('Install the local ONNX runtime from the setup guide or select Pack only.')
  })
  ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href
  ort.env.wasm.numThreads = 1
  let session,
    backend = 'wasm'
  const open = (ep) => ort.InferenceSession.create(bytes, { executionProviders: [ep] })
  if (navigator.gpu) {
    try {
      session = await open('webgpu')
      backend = 'webgpu'
    } catch (e) {
      console.warn('WebGPU unavailable', e)
    }
  }
  session ??= await open('wasm')
  const fixture = session.inputNames[0] === 'rgb' && session.outputNames[0] === 'masks'
  const size = fixture ? 160 : 320,
    area = size * size,
    data = new Float32Array(area * 3)
  const canvas = new OffscreenCanvas(size, size),
    ctx = canvas.getContext('2d', { willReadFrequently: true })
  return {
    get backend() {
      return backend
    },
    async run(source) {
      const { width: w, height: h } = source,
        s = Math.min(size / w, size / h)
      ctx.fillStyle = '#727272'
      ctx.fillRect(0, 0, size, size)
      if (fixture) ctx.drawImage(source, 0, 0, size, size)
      else ctx.drawImage(source, (size - w * s) / 2, (size - h * s) / 2, w * s, h * s)
      const pixels = ctx.getImageData(0, 0, size, size).data
      for (let i = 0; i < area; i++)
        for (let k = 0; k < 3; k++) data[k * area + i] = pixels[4 * i + k] / 255
      const infer = () =>
        session.run({
          [session.inputNames[0]]: new ort.Tensor('float32', data, [1, 3, size, size]),
        })
      let output
      try {
        output = await infer()
      } catch (e) {
        if (backend === 'wasm') throw e
        await session.release()
        session = await open('wasm')
        backend = 'wasm'
        output = await infer()
      }
      if (fixture) return interiors(output.masks.data, w, h, size)
      return decode(Object.values(output), w, h, size)
    },
  }
}
