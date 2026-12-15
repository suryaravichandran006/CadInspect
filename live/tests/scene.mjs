const encode = (a) => Buffer.from(a.buffer).toString('base64')
export function fixture() {
  const w = 320,
    h = 240
  let seed = 3
  const pixels = Uint8Array.from({ length: w * h }, () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return 30 + (seed >>> 25)
  })
  function frame(dx) {
    const out = new Uint8Array(w * h)
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        if (x - dx >= 0 && x - dx < w) out[y * w + x] = pixels[y * w + x - dx]
    return out
  }
  const pack = {
    version: 1,
    K: [500, 500, 160, 120],
    size: [w, h],
    T: {
      R: [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
      ],
      t: [0, 0, 500],
    },
    vertices: [
      [-160, -120, 0],
      [160, -120, 0],
      [160, 120, 0],
      [-160, 120, 0],
    ],
    faces: [
      [0, 1, 2],
      [2, 3, 0],
    ],
    gray: encode(pixels),
    depth: encode(new Float32Array(w * h).fill(500)),
  }
  return { pack, frame }
}
