import type { Pond } from './landscape'

// Pond water in layers of flat tones: depth, the sky in the near half, the shallows and lapping
// dashes of the near shore, the far bank mirrored dark, its trees upside down, and life (glints,
// lily shadows, autumn leaves). Every art pixel of the water takes one tone index; nothing is blended. Big shapes step
// on the pond's own cells and details on art pixels, two to a cell where the cell allows it.

export type PondRow = { pad: number; count: number }

// The pond's oval as rows of square cells of `grid` scene pixels, from its top edge down.
export function pondRows(pond: Pond, margin: number, grid: number): PondRow[] {
  const rows: PondRow[] = []
  for (let y = -pond.ry - margin; y <= pond.ry + margin; y += grid) {
    const span = (pond.rx + margin) * Math.sqrt(Math.max(0, 1 - (y / (pond.ry + margin)) ** 2))
    rows.push({
      pad: Math.max(0, Math.floor((pond.rx + margin - span) / grid)),
      count: Math.max(1, Math.round((span * 2) / grid)),
    })
  }
  return rows
}

// Tone indices, dark to light, then the shallows over mud and three leaf colours.
export const pondTone = {
  dark: 0,
  deep: 1,
  water: 2,
  step: 3,
  sky: 4,
  dash: 5,
  glint: 6,
  shallow: 7,
  leaf: 8,
  // A mirrored tree's leaves and its wood. The trees give these two colours, not the theme.
  mirror: 11,
  wood: 12,
} as const
export const pondTones = 11
export const pondOutside = 255
// A mirrored tree is this share of its height.
export const pondSquash = 0.55

// A far-bank tree on the pond's art columns, foot row first: 0 nothing, 1 leaves, 2 wood. `foot`
// is the art row its foot stands on, and `from` and `to` bound the columns it fills.
export type PondMirror = { foot: number; from: number; to: number; tone: Uint8Array }

export type PondWater = {
  nx: number
  ny: number
  // Scene pixels in an art pixel, and art pixels along a cell.
  step: number
  sub: number
  inside: Uint8Array
  cells: Int32Array
  // The first and last water row of each art column.
  far: Int16Array
  near: Int16Array
  midX: number
  midY: number
  halfW: number
  // Whole cells to the nearest bank, and art pixels to it up to four.
  depth: Float32Array
  edge: Float32Array
  // Art pixels in the shadow under a lily pad.
  shadow: Int32Array
  tone: Uint8Array
}
export type PondMotion = {
  // Seconds on the scene's clock; null holds the water still and leaves the life out.
  time: number | null
  // The wind's period in seconds. Every motion runs whole cycles of it.
  period: number
  // Leaves land on the water and drift this way: 1 east, -1 west, 0 for no leaves.
  leaves: number
  // Where the glint path lies, from -1 at the west bank to 1 at the east.
  path: number
  mirrors: readonly PondMirror[]
}

const turn = Math.PI * 2

// Distance from each water art pixel to the nearest land, in `unit` art pixels, up to `reach`.
function toShore(nx: number, ny: number, inside: Uint8Array, unit: number, reach: number) {
  const out = new Float32Array(nx * ny)
  for (let ay = 0; ay < ny; ay++)
    for (let ax = 0; ax < nx; ax++) {
      if (!inside[ay * nx + ax]) continue
      let best = reach
      for (let dy = -reach; dy <= reach; dy++)
        for (let dx = -reach; dx <= reach; dx++) {
          const x = ax + dx
          const y = ay + dy
          if (x < 0 || y < 0 || x >= nx || y >= ny || !inside[y * nx + x])
            best = Math.min(best, Math.hypot(dx, dy))
        }
      out[ay * nx + ax] = best / unit
    }
  return out
}

// `pads` are the rows of water just under each lily pad, in scene pixels from the oval's corner.
export function pondWaterShape(
  rows: readonly PondRow[],
  grid: number,
  pads: readonly { x: number; y: number; width: number }[] = [],
): PondWater {
  const sub = grid % 2 ? 1 : 2
  const step = grid / sub
  const nx = Math.max(...rows.map(row => row.pad + row.count)) * sub
  const ny = rows.length * sub
  const inside = new Uint8Array(nx * ny)
  rows.forEach((row, cy) => {
    for (let ay = cy * sub; ay < (cy + 1) * sub; ay++)
      inside.fill(1, ay * nx + row.pad * sub, ay * nx + (row.pad + row.count) * sub)
  })
  const far = new Int16Array(nx).fill(-1)
  const near = new Int16Array(nx).fill(-1)
  const cells: number[] = []
  for (let ay = 0; ay < ny; ay++)
    for (let ax = 0; ax < nx; ax++) {
      if (!inside[ay * nx + ax]) continue
      cells.push(ay * nx + ax)
      if (far[ax] < 0) far[ax] = ay
      near[ax] = ay
    }
  // The cells of the deep middle share one value, so the deep tone steps on the pond's grid.
  const depth = toShore(nx, ny, inside, sub, 7 * sub)
  for (let ay = 0; ay < ny; ay += sub)
    for (let ax = 0; ax < nx; ax += sub) {
      let least = Infinity
      for (let dy = 0; dy < sub; dy++)
        for (let dx = 0; dx < sub; dx++) least = Math.min(least, depth[(ay + dy) * nx + ax + dx])
      least = Math.ceil(least - 0.01)
      for (let dy = 0; dy < sub; dy++)
        for (let dx = 0; dx < sub; dx++) depth[(ay + dy) * nx + ax + dx] = least
    }
  const shadow: number[] = []
  for (const pad of pads) {
    const ay = Math.floor(pad.y / step)
    if (ay < 0 || ay >= ny) continue
    for (let ax = Math.floor(pad.x / step); ax < Math.ceil((pad.x + pad.width) / step); ax++)
      if (ax >= 0 && ax < nx && inside[ay * nx + ax]) shadow.push(ay * nx + ax)
  }
  const middle = rows[rows.length >> 1]
  return {
    nx,
    ny,
    step,
    sub,
    inside,
    cells: Int32Array.from(cells),
    far,
    near,
    midX: (middle.pad + middle.count / 2) * sub,
    midY: ny / 2,
    halfW: (middle.count * sub) / 2,
    depth,
    edge: toShore(nx, ny, inside, 1, 4),
    shadow: Int32Array.from(shadow),
    tone: new Uint8Array(nx * ny).fill(pondOutside),
  }
}

const hash = (seed: number) => {
  let value = Math.imul(seed ^ 0x9e3779b9, 0x85ebca6b)
  value ^= value >>> 13
  value = Math.imul(value, 0xc2b2ae35)
  value ^= value >>> 16
  return (value >>> 0) / 4294967296
}

// A glint lives 0.6 s: one pixel, three, five, then it splits. [share of its life, [dx, tone]].
const glintFrames: [number, [number, number][]][] = [
  [0.15, [[0, 6]]],
  [
    0.3,
    [
      [-1, 5],
      [0, 6],
      [1, 5],
    ],
  ],
  [
    0.65,
    [
      [-2, 5],
      [-1, 6],
      [0, 6],
      [1, 6],
      [2, 5],
    ],
  ],
  [
    0.85,
    [
      [-2, 5],
      [-1, 6],
      [1, 6],
      [2, 5],
    ],
  ],
  [
    1,
    [
      [-2, 5],
      [2, 5],
    ],
  ],
]
// A ring where a leaf lands: five frames of 0.2 s as half widths and half heights in art pixels.
const ringFrames = [
  [1, 0],
  [2, 1],
  [4, 2],
  [6, 3],
  [8, 4],
]
const leaf = { float: 3, sink: 0.6, drift: 2 }

// Events repeat every wind period at new spots. One that starts late in a period runs on into
// the next, so both periods are looked at.
function eachEvent(
  time: number,
  period: number,
  count: number,
  salt: number,
  visit: (age: number, roll: (n: number) => number, index: number) => void,
) {
  const now = Math.floor(time / period)
  for (const lap of [now - 1, now])
    for (let index = 0; index < count; index++) {
      const seed = (lap * 97 + index) * 8 + salt
      visit(time - (lap + hash(seed)) * period, n => hash(seed * 31 + n), index)
    }
}

function ring(water: PondWater, ax: number, ay: number, frame: number) {
  const { nx, ny, inside, tone } = water
  const scale = 2 / water.step
  const rx = Math.max(1, Math.round(ringFrames[frame][0] * scale))
  const ry = Math.round(ringFrames[frame][1] * scale)
  const within = (dx: number, dy: number) => (dx / (rx + 0.5)) ** 2 + (dy / (ry + 0.5)) ** 2 <= 1
  for (let dy = -ry; dy <= ry; dy++)
    for (let dx = -rx; dx <= rx; dx++) {
      const rim =
        within(dx, dy) &&
        !(within(dx - 1, dy) && within(dx + 1, dy) && within(dx, dy - 1) && within(dx, dy + 1))
      // A wide ring breaks at its two ends.
      if (!rim || (frame >= 3 && Math.abs(dy) < ry / 2)) continue
      const x = ax + dx
      const y = ay + dy
      if (x < 0 || y < 0 || x >= nx || y >= ny) continue
      const i = y * nx + x
      if (inside[i] && tone[i] >= pondTone.deep && tone[i] <= pondTone.sky)
        tone[i] = frame < 3 ? pondTone.dash : pondTone.step
    }
}

// Fills `water.tone` for one pose and returns it.
export function pondWaterTones(water: PondWater, motion: PondMotion) {
  const { nx, ny, sub, cells, inside, far, near, tone, midX, midY, halfW } = water
  const time = motion.time ?? 0
  const phase = (cycles: number) => (turn * cycles * time) / motion.period
  // Spatial rates below are per two scene pixels.
  const unit = water.step / 2

  // 1 and 2. Darker away from the bank in the far quarter, then two steps of sky toward the viewer.
  for (const i of cells) {
    // Rows from the far bank of its column, counted in whole cells.
    const from = Math.floor((((i / nx) | 0) - far[i % nx]) / sub) * sub
    tone[i] =
      from >= ny / 2
        ? pondTone.sky
        : from >= ny / 4
          ? pondTone.step
          : water.depth[i] > 2
            ? pondTone.deep
            : pondTone.water
  }

  // 4. The near and side shore: one art pixel of shallows, and light dashes that lap two art
  // pixels out, step to three and come back, twice in a wind period.
  const lap = Math.sin(phase(2)) > 0.35 ? 3 : 2
  const aspect = (2 * halfW) / ny
  for (const i of cells) {
    const ay = (i / nx) | 0
    if (ay < midY || water.edge[i] > 3.5) continue
    if (water.edge[i] < 1.5) tone[i] = pondTone.shallow
    else if (Math.round(water.edge[i]) === lap) {
      const along = Math.atan2((ay - midY) * aspect, (i % nx) - midX) * halfW * unit
      const dash = Math.sin(along * 0.55 - phase(2)) + 0.6 * Math.sin(along * 0.23 + 1.3 - phase(1))
      if (dash > 0.55) tone[i] = pondTone.dash
    }
  }

  // 5. The far bank mirrored dark: solid rows, then one row a tone up with dark dashes that drift
  // along the bank once in a wind period.
  const mirrored = sub === 2 ? 4 : 3
  for (let ax = 0; ax < nx; ax++) {
    if (far[ax] < 0 || far[ax] >= midY) continue
    const drift =
      Math.sin(ax * unit * 0.6 - phase(1) + 5.1) + 0.6 * Math.sin(ax * unit * 0.23 + 3 - phase(1))
    const depth = Math.min(mirrored, near[ax] - far[ax])
    for (let row = 0; row < depth; row++)
      tone[(far[ax] + row) * nx + ax] =
        row < mirrored - 1 || drift > 0.3 ? pondTone.dark : pondTone.deep
  }

  // 3. The far bank's trees upside down from their feet, over the mirrored bank they stand in
  // front of. Rows slide one art pixel sideways in a slow wave, none at the foot. Away from the
  // foot the water shows through in whole rows: one row in three, then every other row.
  for (const mirror of motion.mirrors) {
    const rows = mirror.tone.length / nx
    for (let row = Math.max(0, -mirror.foot); mirror.foot + row < ny; row++) {
      const source = Math.floor(row / pondSquash)
      if (source >= rows) break
      const ay = mirror.foot + row
      if (row >= 10 ? ay % 2 === 0 : row >= 4 && ay % 3 === 0) continue
      const slide = row < 3 ? 0 : Math.round(Math.sin(ay * unit * 0.75 - phase(2)))
      for (let ax = Math.max(mirror.from, -slide); ax < Math.min(mirror.to, nx - slide); ax++) {
        const kind = mirror.tone[source * nx + ax]
        const i = ay * nx + ax + slide
        if (kind && inside[i] && tone[i] <= pondTone.sky) tone[i] = pondTone.mirror + kind - 1
      }
    }
  }

  // 6. Life.
  for (const i of water.shadow) tone[i] = pondTone.dark
  if (motion.time === null) return tone
  if (motion.leaves)
    eachEvent(time, motion.period, 2, 2, (age, roll) => {
      if (age < 0 || age >= leaf.float + leaf.sink) return
      const ax = Math.round(midX + (roll(1) - 0.5) * halfW * 1.4)
      const ay = Math.round(midY + (roll(2) - 0.5) * ny * 0.5)
      if (age < 1) ring(water, ax, ay, Math.floor(age / 0.2))
      const x = ax + motion.leaves * Math.floor(Math.min(age, leaf.float) * leaf.drift)
      if (x < 0 || x >= nx || ay < 0 || ay + 1 >= ny) return
      const i = ay * nx + x
      if (!inside[i] || !inside[i + nx]) return
      tone[i + nx] = pondTone.dark
      if (age < leaf.float) tone[i] = pondTone.leaf + Math.floor(roll(3) * 3)
    })
  // Ten glints a period on the sky-lit water. Half fall in a narrow column, the glint path.
  const margin = Math.min(8, nx >> 2)
  const path = Math.round(midX + Math.max(-0.6, Math.min(0.6, motion.path)) * halfW)
  eachEvent(time, motion.period, 10, 1, (age, roll, index) => {
    const onPath = index < 5
    const life = (onPath ? age : age + motion.period * 0.67 * roll(4)) / 0.6
    if (life < 0 || life >= 1) return
    const ax = onPath
      ? path + Math.round((roll(1) - 0.5) * 6)
      : margin + Math.floor(roll(1) * (nx - margin * 2))
    const ay = Math.floor(midY + roll(2) * (ny / 2 - 2))
    if (ay < 0 || ay >= ny) return
    for (const [dx, light] of glintFrames.find(([until]) => life < until)![1]) {
      const x = ax + dx
      if (x < 0 || x >= nx) continue
      const i = ay * nx + x
      if (inside[i] && tone[i] >= pondTone.water && tone[i] <= pondTone.sky) tone[i] = light
    }
  })
  return tone
}
