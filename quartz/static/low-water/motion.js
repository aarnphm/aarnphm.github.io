// Pose the author's named stroke ranges from their rest coordinates. The export stays a
// standard .splat file; all motion, including ellipsoid orientation, lives in the viewer.
window.createGardenSplatMotion = function (bytes, rig) {
  const count = bytes.byteLength / 32
  if (!count || count !== rig.count) throw new Error('Model and motion counts differ')
  const posed = bytes.slice(0)
  const base = new Float32Array(bytes),
    floats = new Float32Array(posed)
  const source = new Uint8Array(bytes),
    rgba = new Uint8ClampedArray(posed)
  const tau = 2 * Math.PI
  const clamp = (value, lo, hi) => Math.max(lo, Math.min(hi, value))

  function tint(k, light) {
    for (let c = 24; c < 27; c++) rgba[k * 32 + c] = source[k * 32 + c] + light
  }

  // Apply a world rotation both to the centre and to the principal axes of the Gaussian.
  function rigid(k, pivot, qw, qx, qy, qz, tx, ty, tz) {
    const j = k * 8,
      n = k * 32 + 28
    const x = base[j] - pivot[0],
      y = base[j + 1] - pivot[1],
      z = base[j + 2] - pivot[2]
    const ax = 2 * (qy * z - qz * y),
      ay = 2 * (qz * x - qx * z),
      az = 2 * (qx * y - qy * x)
    floats[j] = base[j] + tx + qw * ax + qy * az - qz * ay
    floats[j + 1] = base[j + 1] + ty + qw * ay + qz * ax - qx * az
    floats[j + 2] = base[j + 2] + tz + qw * az + qx * ay - qy * ax
    const w = source[n] - 128,
      i = source[n + 1] - 128,
      v = source[n + 2] - 128,
      s = source[n + 3] - 128
    rgba[n] = 128 + qw * w - qx * i - qy * v - qz * s
    rgba[n + 1] = 128 + qw * i + qx * w + qy * s - qz * v
    rgba[n + 2] = 128 + qw * v - qx * s + qy * w + qz * i
    rgba[n + 3] = 128 + qw * s + qx * v - qy * i + qz * w
  }

  function animate(group, t, bearing) {
    const { kind, start, stop, pivot } = group
    const [px, py, pz] = pivot
    const phase = px * 1.7 + pz * 0.54
    const gust = Math.sin(1.48 * t - phase) * 0.68 + Math.sin(2.77 * t - phase * 0.51) * 0.32
    const bob = 0.055 * Math.sin(t * 2.05)
    if (kind === 'wheel' || kind === 'boat') {
      const wheel = kind === 'wheel'
      const angle = wheel ? (-t * tau) / 7.8 : 0.095 * Math.sin(t * 2.05)
      const c = Math.cos(angle / 2),
        s = Math.sin(angle / 2)
      for (let k = start; k < stop; k++)
        rigid(k, pivot, c, wheel ? 0 : s, 0, wheel ? s : 0, 0, wheel ? 0 : bob, 0)
      return
    }
    if (kind === 'tern' || kind === 'butterfly') {
      const bird = kind === 'tern'
      const a = t * (bird ? 0.76 + px * 0.07 : 1.32 + px * 0.11)
      const dx = -(bird ? 0.95 : 0.56) * Math.sin(a)
      const dz = (bird ? 0.65 : 0.25) * (1 - Math.cos(a))
      const dy = (bird ? 0.115 : 0.22) * Math.sin(2 * a)
      const heading = Math.atan2(
        (bird ? 0.65 : 0.25) * Math.sin(a),
        (bird ? 0.95 : 0.56) * Math.cos(a),
      )
      const cy = Math.cos(heading / 2),
        sy = Math.sin(heading / 2)
      const flap = Math.sin(t * (bird ? 7.2 : 12.5) + phase) * (bird ? 0.51 : 1.08)
      for (let k = start; k < stop; k++) {
        const wing = base[k * 8 + 2] - pz
        const angle = Math.abs(wing) > 0.024 ? -Math.sign(wing) * flap + 0.17 * Math.sin(a) : 0
        const cx = Math.cos(angle / 2),
          sx = Math.sin(angle / 2)
        rigid(k, pivot, cy * cx, cy * sx, sy * cx, -sy * sx, dx, dy, dz)
      }
      return
    }
    for (let k = start; k < stop; k++) {
      const j = k * 8,
        x = base[j],
        y = base[j + 1],
        z = base[j + 2]
      switch (kind) {
        case 'water': {
          const wave = Math.sin(3.5 * z - 2.5 * t + 0.68 * Math.sin(x * 2.1))
          floats[j + 1] = y + 0.019 * wave
          tint(k, 7 * wave)
          break
        }
        case 'whitecap': {
          const wave = Math.sin(3 * z - 2.5 * t + x)
          floats[j] = x + 0.12 * wave
          floats[j + 2] = z + 0.09 * Math.sin(1.6 * t + x)
          rgba[k * 32 + 27] = source[k * 32 + 27] * (0.55 + 0.45 * wave)
          break
        }
        case 'fall': {
          const streak = Math.sin(17 * y + 9 * t + 3 * x)
          floats[j + 1] = y + 0.037 * streak
          tint(k, 26 * streak)
          break
        }
        case 'spray': {
          const age = (t * (0.93 + 0.2 * Math.sin(k * 2.39)) + k * 0.618034) % 1
          floats[j] = x + age * (x - px) * 0.55
          floats[j + 1] = py + 0.37 * 4 * age * (1 - age)
          floats[j + 2] = z + 0.34 * age
          rgba[k * 32 + 27] = 218 * Math.sin(age * Math.PI)
          break
        }
        case 'wake': {
          const age = (t * 0.79 + Math.abs(px) * 1.12) % 1
          floats[j] = px + (x - px) * (0.75 + 0.92 * age)
          floats[j + 2] = pz + (z - pz) * (0.75 + 0.92 * age) + 0.16 * age
          rgba[k * 32 + 27] = 234 * Math.sin(age * Math.PI)
          break
        }
        case 'flag': {
          const reach = Math.max(0, x - px)
          floats[j + 2] = pz + reach * (0.22 * Math.sin(8 * reach - 5 * t) + 0.12 * gust)
          floats[j + 1] = y + reach * 0.085 * Math.sin(6 * reach - 4.5 * t)
          break
        }
        case 'foliage':
        case 'reed': {
          const height = Math.max(0, y - py)
          const bend = height * (kind === 'reed' ? 0.47 : 0.13) * gust
          floats[j] = x + bend
          floats[j + 1] = y - 0.08 * Math.abs(bend)
          floats[j + 2] = z - 0.29 * bend
          break
        }
        case 'linen': {
          const angle = Math.atan2(y - py, pz - z)
          const loose = Math.max(0, angle - 0.75)
          const gathered = angle - loose * (0.21 + 0.2 * Math.sin(1.24 * t - px * 0.83))
          const radius =
            Math.hypot(y - py, z - pz) + 0.042 * loose * (1 + Math.sin(3.9 * t + 7 * x))
          floats[j + 1] = py + radius * Math.sin(gathered)
          floats[j + 2] = pz - radius * Math.cos(gathered)
          break
        }
        case 'line':
          floats[j + 1] = y + bob * clamp((z - pz) / 0.62, 0, 1)
          break
        case 'lamp': {
          const pulse = Math.max(0, Math.cos((t * tau) / 4.8 - bearing)) ** 10
          tint(k, 63 * pulse - 11)
          floats[j + 3] = base[j + 3] * (1 + 0.35 * pulse)
          break
        }
      }
    }
  }
  return {
    floats,
    words: new Uint32Array(posed),
    pose(t, bearing) {
      for (const group of rig.groups) animate(group, t, bearing)
    },
  }
}
