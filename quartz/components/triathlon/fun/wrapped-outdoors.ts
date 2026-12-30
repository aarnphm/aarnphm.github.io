import type { WrappedYear } from '../../../util/triathlon-wrapped'
import { jogger } from './wrapped-jog'
import { annotate, brush, dice, stage, trail, turn, type Put } from './wrapped-paint'
import { atlases, lanes, parkRoad, ropes } from './wrapped-plates'

type Pen = CanvasRenderingContext2D
const sports = ['swim', 'bike', 'run'] as const
const count = (n: number) => n.toLocaleString('en-US')

// A flower for each sport on each day, planted by date and as tall as the time it took.
interface Bloom {
  name: `bloom-${(typeof sports)[number]}-${0 | 1}`
  x: number
  y: number
  size: number
  seed: number
}
const beds = new WeakMap<WrappedYear, Bloom[]>()

function plant(year: WrappedYear): Bloom[] {
  const start = Date.parse(year.first)
  const span = Math.max(1, Date.parse(year.last) - start)
  const longest = Math.max(1, ...year.days.flatMap(day => sports.map(sport => day[sport])))
  const roll = dice(year.year + Number(year.month ?? 0))
  const planted = year.days.flatMap(day =>
    sports.filter(sport => day[sport]).map(sport => ({ day, sport })),
  )
  const room = Math.max(0.8, Math.min(1.5, Math.sqrt(110 / planted.length)))
  return planted
    .map(({ day, sport }): Bloom => {
      const share = Math.sqrt(day[sport] / longest)
      return {
        name: `bloom-${sport}-${roll() < 0.5 ? 0 : 1}`,
        x: 62 + (956 * (Date.parse(day.date) - start)) / span + (roll() - 0.5) * 22,
        y: 500 - 385 * share ** 1.25 - (roll() - 0.3) * 60 * (1 - share),
        size: Math.min(1.15, (0.18 + 0.9 * share ** 1.6) * room),
        seed: roll(),
      }
    })
    .sort((a, b) => a.y - b.y)
}

const root = 575
const swaying = 45

// The low flowers are one layer that leans as a whole; only the tall ones move by themselves.
const thickets = new WeakMap<WrappedYear, HTMLCanvasElement>()

function flower(put: Put<Bloom['name'] | 'stem'>, bloom: Bloom, wind: number) {
  const { name, x, y, size, seed } = bloom
  const height = root - y
  const angle = wind * 0.012 * (0.6 + height / 300)
  const [dx, dy] = [height * Math.sin(angle), height * Math.cos(angle)]
  put('stem', x + dx / 2, root - dy / 2, { sx: 0.35 + size * 0.75, sy: height / 290, angle })
  put(name, x + dx, root - dy, { scale: size, angle: angle * 3 + (seed - 0.5) * 0.5 })
}

export function meadow(ctx: Pen, year: WrappedYear, phase: number, mono: string) {
  const put = stage(ctx, 'year', atlases.year)
  if (!put) return
  annotate(ctx, 'a bloom for each sport, each day', mono, 484, 92)
  put('sun', 958, 116, { scale: 1.1 })
  put('scene', 0, 222)
  let bed = beds.get(year)
  if (!bed) beds.set(year, (bed = plant(year)))
  const gust = Math.sin(phase * turn)
  for (const bloom of bed.slice(0, swaying)) {
    // The wind crosses the field from the left; tall stems give more.
    const own = 0.4 * Math.sin(2 * phase * turn + bloom.seed * turn)
    flower(put, bloom, Math.sin(phase * turn - bloom.x / 170) + own)
  }
  let thicket = thickets.get(year)
  if (!thicket) {
    thicket = document.createElement('canvas')
    thicket.width = 1080
    thicket.height = 645
    const layer = thicket.getContext('2d')
    const plot = layer && brush(layer, 'year', atlases.year)
    if (plot) for (const bloom of bed.slice(swaying)) flower(plot, bloom, 0)
    thickets.set(year, thicket)
  }
  ctx.save()
  ctx.translate(0, root)
  ctx.transform(1, 0, -0.012 * gust, 1, 0, 0)
  ctx.drawImage(thicket, 0, -root)
  ctx.restore()
  put('front', 0, 470)
  // One bee goes once round the field.
  const flight = (t: number) => 540 + 440 * Math.sin(t * turn + 0.4)
  const x = flight(phase)
  put('bee', x, 142 + 40 * Math.sin(2 * phase * turn) + 7 * Math.sin(9 * phase * turn), {
    sx: flight(phase + 0.001) > x ? 0.95 : -0.95,
    sy: 0.95,
  })
}

// A length out and a length back. The ropes carry one float per swim.
export function pool(ctx: Pen, year: WrappedYear, cycle: number, mono: string) {
  const put = stage(ctx, 'swim', atlases.swim)
  if (!put) return
  // A still print catches the swimmer mid-length.
  const phase = (cycle + 0.22) % 1
  const top = 58
  put('scene', 0, top)
  // Turns are quick, so the middle of each length is even.
  const back = phase >= 0.5
  const [from, to] = back ? [lanes[1][1], lanes[1][0]] : lanes[2]
  const t = (phase * 2) % 1
  const way = 0.1 + 0.82 * (0.5 - 0.5 * Math.cos(Math.PI * (0.12 + 0.76 * t)))
  const x = from[0] + (to[0] - from[0]) * way
  const y = from[1] + (to[1] - from[1]) * way + top
  const ahead = back ? -1 : 1
  ctx.lineCap = 'round'
  for (const [side, length] of [
    [-1, 150],
    [1, 190],
  ]) {
    ctx.beginPath()
    ctx.moveTo(x + 44 * ahead, y + 3 * side)
    ctx.quadraticCurveTo(x - 40 * ahead, y + 13 * side, x - length * ahead, y + 17 * side)
    ctx.strokeStyle = 'rgba(255,255,255,.72)'
    ctx.lineWidth = 5
    ctx.stroke()
  }
  const stroke = Math.floor(phase * 24) % 2 ? 1 : 0
  put(`crawl-${back ? 'l' : 'r'}-${stroke}`, x, y + 1.5 * Math.sin(phase * 24 * Math.PI), {
    scale: 1.08,
  })
  const swims = year.sports.swim.count
  for (const [i, [a, b]] of ropes.entries()) {
    ctx.beginPath()
    ctx.moveTo(a[0], a[1] + top)
    ctx.lineTo(b[0], b[1] + top)
    ctx.strokeStyle = '#f7fdfb'
    ctx.lineWidth = 3
    ctx.stroke()
    const floats = Math.floor(swims / ropes.length) + (i < swims % ropes.length ? 1 : 0)
    const scale = Math.min(1.2, 760 / floats / 21)
    for (let k = 0; k < floats; k++) {
      const t = (k + 0.5) / floats
      const y = a[1] + (b[1] - a[1]) * t + top + 1.6 * Math.sin(2 * phase * turn - t * 9 + i * 1.7)
      const name = t < 0.16 || t > 0.84 ? 'float-hot' : k % 2 ? 'float-white' : 'float-swim'
      put(name, a[0] + (b[0] - a[0]) * t, y, { scale })
    }
  }
  annotate(ctx, `${count(swims)} floats, one per swim`, mono)
}

// One footprint per run around a loop on the sand. The runner keeps lapping it, and the prints
// are freshest right behind.
const beach = trail(
  Array.from({ length: 28 }, (_, i): [number, number] => {
    const x = 392 * Math.cos((i / 28) * turn)
    return [500 + x, 440 + 0.04 * x - 78 * Math.sin((i / 28) * turn)]
  }),
  true,
)

export function shore(ctx: Pen, year: WrappedYear, phase: number, mono: string) {
  const put = stage(ctx, 'run', atlases.run)
  const run = jogger(ctx)
  if (!put || !run) return
  put('scene', 0, 30)
  const runs = year.sports.run.count
  const { length } = beach
  const step = length / runs
  const scale = Math.max(0.5, Math.min(1.05, step / 26))
  // Opens on the near side, where the runner is clear of the station.
  const lap = (phase + 36 / 52) % 1
  for (let i = 0; i < runs; i++) {
    const at = (i + 0.5) * step
    const { x, y, angle } = beach.walk(at)
    const side = i % 2 ? 9 : -9
    const age = (lap - at / length + 1) % 1
    put(
      i % 2 ? 'print-1' : 'print-0',
      x - side * Math.sin(angle),
      y + side * 0.6 * Math.cos(angle),
      { sx: scale, sy: scale * 0.8, angle, alpha: 1 - 0.6 * age },
    )
  }
  const { x, y, angle } = beach.walk(lap * length)
  // The sand is seen at a slant, so a heading on it is steeper than its line on the page.
  const heading = Math.atan2(-Math.sin(angle) / 0.56, Math.cos(angle))
  run(x, y, { heading, lap, frames: 52, scale: 1.25 })
  annotate(ctx, `${count(runs)} footprints, one per run`, mono)
}

// High Park seen from the south-east, north to the left. A petal comes down for every lap.
const road = trail(parkRoad, true)
const falls = new Map<number, HTMLCanvasElement>()
const petal = (ctx: Pen, x: number, y: number, angle: number, size: number, pale: boolean) => {
  ctx.beginPath()
  ctx.ellipse(x, y, 6.2 * size, 3.9 * size, angle, 0, turn)
  ctx.fillStyle = pale ? '#ffe9f1' : '#ff9cc2'
  ctx.fill()
}
const airborne = 12

function scatter(laps: number) {
  const known = falls.get(laps)
  if (known) return known
  const layer = document.createElement('canvas')
  layer.width = 1080
  layer.height = 645
  const ctx = layer.getContext('2d')
  if (!ctx) return layer
  const roll = dice(598)
  // They gather under the cherries on the west side and thin out across the park.
  for (let left = laps; left > 0; ) {
    const near = roll() < 0.62
    const spread = Math.sqrt(-2 * Math.log(roll() + 1e-6))
    const spin = roll() * turn
    const x = near ? 190 + 150 * spread * Math.cos(spin) : 40 + 1000 * roll()
    const y = near ? 355 + 75 * spread * Math.sin(spin) : 90 + 400 * roll()
    const wet = ((x - 342) / 150) ** 2 + ((y - 442) / 38) ** 2 < 1
    if (wet || x < 16 || x > 1064 || y < 92 + x * 0.04 || y > 478 + x * 0.045) continue
    petal(ctx, x, y, roll() * turn, 0.75 + roll() * 0.5, roll() < 0.4)
    left--
  }
  falls.set(laps, layer)
  return layer
}

export function park(ctx: Pen, year: WrappedYear, phase: number, mono: string) {
  const put = stage(ctx, 'park', atlases.park)
  if (!put) return
  const top = 22
  put('scene', 0, top)
  const { laps } = year.park
  // The last few laps are still in the air.
  const falling = Math.min(airborne, Math.floor(laps / 4))
  ctx.drawImage(scatter(laps - falling), 0, 0)
  const { x, y, angle } = road.walk(phase * road.length)
  put(Math.cos(angle) < 0 ? 'park-rider-l' : 'park-rider-r', x, y + top - 24, {
    scale: 0.78,
    angle: Math.max(-0.3, Math.min(0.3, Math.sin(angle) * Math.sign(Math.cos(angle)) * 0.4)),
  })
  for (let i = 0; i < falling; i++) {
    const t = (phase + i / falling) % 1
    const drift = 90 + ((i * 397) % 880)
    const swing = Math.sin((t * 2 + i) * turn)
    ctx.save()
    ctx.globalAlpha = Math.min(1, 8 * t, 8 * (1 - t))
    petal(ctx, drift + 60 * t + 16 * swing, 70 + 400 * t, swing + i, 1.25, i % 2 === 0)
    ctx.restore()
  }
  annotate(ctx, `${count(laps)} petals, one per lap`, mono, 1032, 84)
}
