import { Surface } from './render.mjs'
let surface
import { project } from './geometry.mjs'
const $ = (id) => document.getElementById(id)
const video = document.querySelector('video'),
  canvas = document.querySelector('canvas')
const ctx = canvas.getContext('2d')
const inputs = [$('pack'), $('model'), $('clip'), $('segment')]
let worker,
  pack,
  url,
  run = 0,
  active = false,
  history = [],
  last = 0

function draw(result) {
  const { image, T, instances, cloud } = result
  if ($('masks').checked)
    for (const obj of instances) {
      const color = [
        [45, 220, 170],
        [251, 175, 56],
        [106, 181, 255],
        [237, 128, 201],
      ][obj.id % 4]
      for (const i of obj.pixels)
        for (let j = 0; j < 3; j++)
          image.data[4 * i + j] = 0.58 * image.data[4 * i + j] + 0.42 * color[j]
    }
  const target = instances.find((o) => o.id === result.targetId)
  if ($('cad').checked && !$('wire').checked)
    surface.render(image.data, T, target, Number($('opacity').value) / 100)
  else surface.reset()
  ctx.putImageData(image, 0, 0)
  if (T && $('cad').checked && $('wire').checked) {
    const points = pack.vertices.map((p) => project(pack.K, T, p))
    ctx.strokeStyle = '#57ffcf'
    ctx.lineWidth = 1.1
    ctx.beginPath()
    for (const [a, b, c] of pack.faces) {
      if (!points[a] || !points[b] || !points[c]) continue
      ctx.moveTo(...points[a])
      ctx.lineTo(...points[b])
      ctx.lineTo(...points[c])
      ctx.closePath()
    }
    ctx.stroke()
  }
  ctx.fillStyle = '#ffcb45'
  for (const [x, y] of cloud) ctx.fillRect(x - 1, y - 1, 2, 2)
  if ($('masks').checked)
    for (const obj of instances) {
      const [x, y] = obj.box
      ctx.font = 'bold 13px system-ui'
      ctx.strokeStyle = '#17231e'
      ctx.lineWidth = 3
      ctx.strokeText('#' + obj.id, x, y + 14)
      ctx.fillStyle = obj.id === result.targetId ? '#57ffcf' : 'white'
      ctx.fillText('#' + obj.id, x, y + 14)
    }
  canvas.hidden = false
  $('intro').hidden = true
}

function download(name, body) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([body], { type: 'application/octet-stream' }))
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 30000)
}
function stop(message = 'Stopped') {
  active = false
  run++
  video.pause()
  video.srcObject?.getTracks().forEach((t) => t.stop())
  video.srcObject = null
  video.removeAttribute('src')
  video.load()
  if (url) URL.revokeObjectURL(url)
  url = null
  inputs.forEach((el) => (el.disabled = false))
  $('stop').disabled = true
  $('start').disabled = !$('pack').files.length
  $('status').textContent = 'Idle'
  $('note').textContent = message
}
async function frame(id) {
  if (id !== run || !active) return
  if (video.ended) return stop('Recording complete')
  if (Math.abs(((video.videoWidth / video.videoHeight) * canvas.height) / canvas.width - 1) > 0.01)
    return stop('Lens aspect ratio changed. Use the calibrated orientation and crop.')
  try {
    const time = performance.now()
    const bitmap = await createImageBitmap(video)
    if (run !== id) {
      bitmap.close()
      return
    }
    worker.postMessage({ frame: bitmap, time, cloud: $('cloud').checked }, [bitmap])
  } catch (e) {
    if (run === id) stop(e.message)
  }
}
function schedule(id) {
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(() => frame(id))
  else requestAnimationFrame(() => frame(id))
}
async function capture(id) {
  const file = $('clip').files[0]
  if (file) video.src = url = URL.createObjectURL(file)
  else {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: 'environment' },
        aspectRatio: { ideal: canvas.width / canvas.height },
        width: { ideal: canvas.width },
        height: { ideal: canvas.height },
      },
    })
    if (run !== id) {
      stream.getTracks().forEach((t) => t.stop())
      return
    }
    video.srcObject = stream
    stream.getVideoTracks()[0].onended = () => {
      if (run === id) stop('Camera disconnected')
    }
  }
  await video.play()
  if (id === run) frame(id)
}
async function start() {
  const id = ++run
  active = true
  worker?.terminate()
  history = []
  last = 0
  canvas.hidden = true
  $('intro').hidden = false
  for (const name of [
    'runtime',
    'fps',
    'latency',
    'support',
    'error',
    'points',
    'frameTime',
    'keyframes',
  ])
    $(name).textContent = '—'
  inputs.forEach((el) => (el.disabled = true))
  $('capture').disabled = $('start').disabled = $('save').disabled = $('log').disabled = true
  $('stop').disabled = false
  $('status').textContent = 'Loading'
  $('note').textContent = 'Reading local assets…'
  try {
    if (!window.Worker || !window.OffscreenCanvas || !window.createImageBitmap)
      throw Error('Use a browser with module workers, OffscreenCanvas and ImageBitmap support.')
    if (!$('clip').files.length && !navigator.mediaDevices?.getUserMedia)
      throw Error('Camera access requires HTTPS or localhost. You can also load a recording.')
    const [file, model] = inputs.slice(0, 2).map((el) => el.files[0])
    if (file.size > 16000000 || model?.size > 100000000)
      throw Error('Pack or model exceeds size limit')
    const config = JSON.parse(await file.text())
    let weights = await model?.arrayBuffer()
    const selected = $('segment').value
    if (!weights && selected && selected !== 'gpu') {
      const res = await fetch('./models/' + selected + '.onnx')
      if (!res.ok) throw Error('Missing bundled model. Check the models directory.')
      weights = await res.arrayBuffer()
    }
    if (id !== run) return
    pack = config
    worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' })
    worker.onerror = (e) => {
      if (id === run)
        stop(e.message || 'Worker could not start. Check browser support and script permissions.')
    }
    worker.onmessage = ({ data }) => {
      if (data.capture) return download('keyframes.json', data.capture)
      if (data.ply) return download('scan.ply', data.ply)
      if (id !== run) return
      if (data.error) return stop(data.error)
      if (data.ready) {
        ;[canvas.width, canvas.height] = pack.size
        surface = new Surface(pack)
        $('note').textContent = data.anchors + ' reference features. Opening source…'
        capture(id).catch((e) => {
          if (id === run) stop(e.message)
        })
        return
      }
      draw(data)
      const now = performance.now()
      const row = {
        timeMs: now,
        workerMs: data.ms,
        frameMs: now - data.time,
        state: data.state,
        inliers: data.inliers,
        rmsPx: data.rms,
        points: data.count,
        pose: data.T,
        targetId: data.targetId,
        backend: data.backend,
        objects: data.instances.map(({ id, cls, box }) => ({ id, cls, box })),
      }
      history.push(row)
      if (history.length > 3600) history.shift()
      $('status').textContent = data.state
      $('note').textContent =
        data.state === 'Ambiguous'
          ? 'Multiple poses fit. Show an asymmetric feature.'
          : !data.T
            ? 'Pose lost. Return to the reference view and hold steady.'
            : data.state === 'Relative'
              ? 'Relative tracking. Fusion paused.'
              : 'Move sideways slowly to collect depth.'
      $('runtime').textContent = data.backend
      const prev = history.at(-31) ?? history[0]
      if (last)
        $('fps').textContent =
          ((1000 * Math.min(30, history.length - 1)) / (now - prev.timeMs)).toFixed(1) + ' fps'
      last = now
      $('latency').textContent = data.ms.toFixed(1) + ' ms'
      $('support').textContent = data.inliers
      $('error').textContent = data.T ? data.rms.toFixed(2) + ' px' : '—'
      $('frameTime').textContent = row.frameMs.toFixed(1) + ' ms'
      $('keyframes').textContent = data.keyframes + ' / 16'
      $('capture').disabled = data.keyframes < 2
      $('points').textContent = data.count
      $('save').disabled = !data.count
      $('log').disabled = false
      schedule(id)
    }
    worker.postMessage(
      { pack, weights, gpu: selected === 'gpu' && !weights },
      weights ? [weights] : [],
    )
  } catch (e) {
    if (id === run) stop(e.message)
  }
}
$('pack').onchange = () => ($('start').disabled = !$('pack').files.length)
$('clip').onchange = () =>
  ($('start').textContent = $('clip').files.length ? 'Play recording' : 'Start camera')
$('start').onclick = start
$('stop').onclick = () => stop()
$('capture').onclick = () => worker.postMessage({ capture: true })
$('save').onclick = () => worker.postMessage({ export: true })
$('log').onclick = () => download('frames.json', JSON.stringify(history))
video.onended = () => {
  if (active) stop('Recording complete')
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden && active) stop('Stopped while hidden')
})
window.addEventListener('pagehide', () => {
  if (active) stop()
})
