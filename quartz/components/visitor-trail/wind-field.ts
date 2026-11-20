// One wind for the whole scene. Gusts cross it as patches: each keeps to its own lane across the
// wind, travels at its own speed and has its own strength, and the pattern repeats after one loop.
// Two trees side by side across the wind are hit at different times, and the beat never settles.
// Crowns, falling leaves and the marks on the ground read the same gusts, so they move together.

export type WindShape = 'broadleaf' | 'conifer'
export type Gust = {
  // When its centre crosses the scene's origin, as a share of the loop, and seconds after that.
  at: number
  gap: number
  // Its speed as a multiple of the wind's own.
  pace: number
  // Its lane across the wind, from 0 to 1. A half of 0 is a front as wide as the scene.
  centre: number
  half: number
  strength: number
}
export type WindTables = {
  loop: number
  gust: Float32Array
  breeze: Float32Array
  lean: Record<WindShape, Float32Array>
}

const samples = 1024
// A gust takes about half a second to pass a point; this is the deviation of its bell, in seconds.
const gustSpan = 0.22
// The breeze around a gust is the same bell spread wider. Outside it the air is still.
const breezeSpread = 2.2
// The pattern repeats after this many wind periods: 20 seconds in a light wind, 14 in a gale.
const loopPeriods = 2.4
// A crown is a damped spring: its own period in seconds and its damping ratio. A conifer is
// slower and rings longer, so it rocks back past rest more than once.
const springs: Record<WindShape, { period: number; damping: number }> = {
  broadleaf: { period: 2.2, damping: 0.35 },
  conifer: { period: 2.8, damping: 0.22 },
}

// One front crosses the whole scene with a weaker one 1.3 seconds behind it. Four patches follow
// on lanes of their own; two of them share a lane, the second close behind the first.
export const gusts: readonly Gust[] = [
  { at: 0.93, gap: 0, pace: 1.08, centre: 0.5, half: 0, strength: 1.15 },
  { at: 0.93, gap: 1.3, pace: 1.08, centre: 0.5, half: 0, strength: 0.6 },
  { at: 0.075, gap: 0, pace: 1, centre: 0.44, half: 0.21, strength: 0.6 },
  { at: 0.3, gap: 0, pace: 0.92, centre: 0.7, half: 0.28, strength: 0.75 },
  { at: 0.3, gap: 1.3, pace: 0.92, centre: 0.68, half: 0.3, strength: 0.9 },
  { at: 0.425, gap: 0, pace: 0.83, centre: 0.23, half: 0.26, strength: 0.55 },
]

export const windLoop = (period: number) => period * loopPeriods

// How hard a gust blows at a place across the wind. Outside its lane it is exactly zero.
export function gustWeight(gust: Gust, across: number) {
  if (!gust.half) return gust.strength
  const distance = (across - gust.centre) / gust.half
  const band = Math.exp(-1.4 * distance * distance)
  return band < 0.1 ? 0 : gust.strength * band
}

// Seconds into the loop when a gust's centre reaches a point that lies `travel` seconds downwind
// of the scene's origin at the wind's own speed.
export function gustArrival(gust: Gust, loop: number, travel: number) {
  return gust.at * loop + gust.gap + travel / gust.pace
}

// A mark on the ground shows one gust. This picks it from those that blow at the mark's place,
// the stronger the likelier, with a roll from 0 to 1.
export function gustFor(across: number, roll: number) {
  const weights = gusts.map(gust => gustWeight(gust, across))
  let left = roll * weights.reduce((sum, weight) => sum + weight, 0)
  for (let index = 0; index < weights.length; index++) {
    left -= weights[index]
    if (left < 0) return gusts[index]
  }
  return gusts[0]
}

// The gust's centre passes a mark this share of the loop into the mark's keyframes.
const markLead = 0.34 / loopPeriods

// The animation delay that puts a mark's keyframes on a gust, for an animation as long as the
// loop that counts from the frame clock's zero. It is negative, so the mark never waits to start.
export function markDelay(gust: Gust, loop: number, travel: number) {
  const start = gustArrival(gust, loop, travel) - markLead * loop
  return (((start % loop) + loop) % loop) - loop
}

// A point's place across the wind, from 0 to 1 over the ground: the scene below its top two
// fifths, where the mountains and the sky are.
export function windAcross(
  x: number,
  y: number,
  dx: number,
  dy: number,
  width: number,
  height: number,
) {
  const top = height * 0.4
  const place = (px: number, py: number) => py * dx - px * dy
  const corners = [place(0, top), place(width, top), place(0, height), place(width, height)]
  const low = Math.min(...corners)
  const high = Math.max(...corners)
  if (high <= low) return 0.5
  return Math.min(1, Math.max(0, (place(x, y) - low) / (high - low)))
}

// The lean a crown settles into around one gust: the spring driven by the gust's bell, run until
// it repeats, with its largest swing scaled to 1. The swing past rest afterwards comes out of the
// spring and is negative. The spring is linear, so leans from several gusts add.
function leanTable(gust: Float32Array, loop: number, shape: WindShape) {
  const { period: own, damping } = springs[shape]
  const k = (Math.PI * 2) / own
  const substeps = 4
  const dt = loop / samples / substeps
  const table = new Float32Array(samples)
  let lean = 0
  let speed = 0
  let peak = 0
  for (let lap = 0; lap < 2; lap++)
    for (let index = 0; index < samples; index++) {
      for (let step = 0; step < substeps; step++) {
        speed += (k * k * (gust[index] - lean) - 2 * damping * k * speed) * dt
        lean += speed * dt
      }
      if (lap === 1) {
        table[index] = lean
        peak = Math.max(peak, Math.abs(lean))
      }
    }
  if (peak > 0) for (let index = 0; index < samples; index++) table[index] /= peak
  return table
}

const cache = new Map<number, WindTables>()

// One gust of strength 1 over the loop, by the share of the loop since its centre passed: the
// gust itself, the breeze round it, and the lean a crown answers with.
export function windTables(period: number): WindTables {
  const key = Math.round(period * 100)
  let tables = cache.get(key)
  if (tables) return tables
  const loop = windLoop(period)
  const gust = new Float32Array(samples)
  const breeze = new Float32Array(samples)
  for (let index = 0; index < samples; index++) {
    let since = (index + 0.5) / samples
    since -= Math.round(since)
    const bell = (width: number) => Math.exp(-0.5 * ((since * loop) / width) ** 2)
    gust[index] = bell(gustSpan)
    const air = Math.min(1, 1.6 * bell(gustSpan * breezeSpread))
    // The tail of the bell never reaches zero; still air has to be exactly zero.
    breeze[index] = air < 0.04 ? 0 : air
  }
  tables = {
    loop,
    gust,
    breeze,
    lean: {
      broadleaf: leanTable(gust, loop, 'broadleaf'),
      conifer: leanTable(gust, loop, 'conifer'),
    },
  }
  if (cache.size > 16) cache.clear()
  cache.set(key, tables)
  return tables
}

// Reads a table at u, the share of the loop since a gust's centre passed, in any range.
export function sampleWind(table: Float32Array, u: number) {
  return table[Math.floor((u - Math.floor(u)) * samples) % samples]
}

// What every gust adds at a point: `weights` and `arrivals` are that point's, one per gust, and
// `lag` is the seconds a piece of it lies further downwind.
export function sumWind(
  table: Float32Array,
  loop: number,
  now: number,
  weights: ArrayLike<number>,
  arrivals: ArrayLike<number>,
  lag = 0,
) {
  let sum = 0
  for (let index = 0; index < gusts.length; index++)
    if (weights[index])
      sum +=
        weights[index] * sampleWind(table, (now - arrivals[index] - lag / gusts[index].pace) / loop)
  return sum
}

// The same sum for a point given by its place across the wind and its seconds downwind.
export function windAt(
  table: Float32Array,
  loop: number,
  now: number,
  across: number,
  travel: number,
) {
  let sum = 0
  for (const gust of gusts) {
    const weight = gustWeight(gust, across)
    if (weight) sum += weight * sampleWind(table, (now - gustArrival(gust, loop, travel)) / loop)
  }
  return sum
}

// A leaf clump walks a loop: rest, up, up and downwind, downwind, back. These are the two halves
// of the loop at an angle of the travelling wave, in cells for a clump at the crown's edge in the
// strongest wind.
export function loopAlong(angle: number, breeze: number, gust: number) {
  return (0.9 * breeze + 1.3 * gust) * (0.5 - 0.5 * Math.cos(angle))
}
export function loopUp(angle: number, breeze: number, gust: number) {
  return (0.75 * breeze + 0.5 * gust) * Math.max(Math.sin(angle), 0)
}
