// Grid-distributed Shi–Tomasi corners with deterministic binary patch descriptors.
const offsets = Array.from({ length: 512 }, (_, i) =>
  Math.round(7 * Math.sin(i * 521.73 + 42) * Math.cos(i * 61.31)),
)
export function features(gray, w, h) {
  const smooth = new Uint8Array(w * h)
  for (let i = w + 1; i < gray.length - w - 1; i++)
    smooth[i] = (gray[i] * 4 + gray[i - 1] + gray[i + 1] + gray[i - w] + gray[i + w]) >> 3
  const out = []
  for (let top = 9; top < h - 9; top += 16)
    for (let left = 9; left < w - 9; left += 16) {
      let peak = 900,
        x,
        y
      for (let v = top; v < Math.min(top + 16, h - 9); v++)
        for (let u = left; u < Math.min(left + 16, w - 9); u++) {
          let a = 0,
            b = 0,
            c = 0
          for (let k = -1; k <= 1; k++)
            for (let j = -1; j <= 1; j++) {
              const i = (v + k) * w + u + j
              const dx = smooth[i + 1] - smooth[i - 1],
                dy = smooth[i + w] - smooth[i - w]
              a += dx * dx
              b += dy * dy
              c += dx * dy
            }
          const score = a + b - Math.sqrt((a - b) ** 2 + 4 * c * c)
          if (score > peak) {
            peak = score
            x = u
            y = v
          }
        }
      if (!x) continue
      const d = new Uint32Array(4),
        idx = y * w + x
      for (let j = 0; j < 128; j++) {
        const i = j * 4
        if (
          smooth[idx + offsets[i] + offsets[i + 1] * w] <
          smooth[idx + offsets[i + 2] + offsets[i + 3] * w]
        )
          d[j >> 5] |= 1 << (j & 31)
      }
      out.push({ uv: [x, y], d, peak })
    }
  return out.sort((a, b) => b.peak - a.peak).slice(0, 480)
}
function bits(x) {
  x -= (x >>> 1) & 0x55555555
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333)
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24
}
export function match(ref, current) {
  const selected = new Map()
  for (const f of ref) {
    let best = 33,
      next = 64,
      hit
    for (const g of current) {
      let n = 0
      for (let i = 0; i < 4; i++) n += bits(f.d[i] ^ g.d[i])
      if (n < best) {
        next = best
        best = n
        hit = g
      } else if (n < next) next = n
    }
    if (hit && best < 0.8 * next && best < (selected.get(hit)?.distance ?? Infinity))
      selected.set(hit, { p: f.p, from: f.uv, uv: hit.uv, d: hit.d, distance: best })
  }
  return [...selected.values()]
}

// Local normalized cross-correlation with a quadratic subpixel peak fit.
export function refinePatch(a, b, w, [u, v], [x, y]) {
  function score(dx, dy) {
    let sa = 0,
      sb = 0,
      aa = 0,
      bb = 0,
      ab = 0
    for (let i = -4; i <= 4; i++)
      for (let j = -4; j <= 4; j++) {
        const p = a[(v + i) * w + u + j],
          q = b[(y + i + dy) * w + x + j + dx]
        sa += p
        sb += q
        aa += p * p
        bb += q * q
        ab += p * q
      }
    return (81 * ab - sa * sb) / Math.sqrt(Math.max(1, (81 * aa - sa * sa) * (81 * bb - sb * sb)))
  }
  const peak = score(0, 0)
  if (peak < 0.82) return null
  function offset(l, r) {
    return Math.max(-0.5, Math.min(0.5, (r - l) / (2 * Math.max(0.0001, 2 * peak - l - r))))
  }
  return [x + offset(score(-1, 0), score(1, 0)), y + offset(score(0, -1), score(0, 1))]
}
