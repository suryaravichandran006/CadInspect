import { Mapper } from './map.mjs'
import { classify, Tracker } from './instances.mjs'
import { project } from './geometry.mjs'

export class Pipeline {
  constructor(pack) {
    this.mapper = new Mapper(pack)
    this.tracker = new Tracker()
    if (
      pack.lut &&
      (pack.lut.length !== 4096 ||
        !pack.lut.every((x) => Number.isInteger(x) && x >= 0 && x <= 255))
    )
      throw Error('Invalid classifier')
    this.lut = pack.lut && Uint8Array.from(pack.lut)
    this.gray = new Uint8Array(pack.size[0] * pack.size[1])
    this.mask = new Uint8Array(this.gray.length)
  }
  process(rgba, time, detections = null, showCloud = false) {
    const { mapper, gray, mask, lut } = this
    const {
      K,
      size: [w, h],
    } = mapper.pack
    if (rgba.length !== w * h * 4) throw Error('Frame size changed')
    const instances = detections ?? (lut ? classify(rgba, w, h, lut) : [])
    this.tracker.update(instances, time, rgba)
    const gated = !!(lut || detections)
    mask.fill(0)
    for (let k = instances.length - 1; k >= 0; k--)
      for (const i of instances[k].pixels) mask[i] = k + 1
    for (let i = 0; i < gray.length; i++)
      gray[i] = (77 * rgba[i * 4] + 150 * rgba[i * 4 + 1] + 29 * rgba[i * 4 + 2]) >> 8
    const pose = mapper.step(gray, gated ? mask : null)
    const cloud = []
    if (showCloud && pose)
      for (const { p } of mapper.cloud.values()) {
        const q = project(K, pose.T, p)
        if (q) cloud.push(q)
      }
    return {
      instances,
      targetId: instances[pose?.target - 1]?.id,
      T: pose?.T,
      rms: pose?.rms,
      inliers: pose?.inliers.length ?? 0,
      state: mapper.state,
      count: mapper.cloud.size,
      keyframes: mapper.capture.frames.length,
      cloud,
    }
  }
}
