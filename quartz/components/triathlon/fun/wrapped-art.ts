import type { WrappedYear } from '../../../util/triathlon-wrapped'
import { drawBike } from './wrapped-watts-art'

export interface WrappedPalette {
  paper: string
  ink: string
  swim: string
  bike: string
  run: string
  accent: string
}

const tau = 2 * Math.PI
const sports: ('swim' | 'bike' | 'run')[] = ['swim', 'bike', 'run']
type Canvas = CanvasRenderingContext2D

// One bead goes once round the year, a High Park lap and the biggest day.
function bead(ctx: Canvas, x: number, y: number, r: number, colors: WrappedPalette) {
  ctx.beginPath()
  ctx.arc(x, y, r, 0, tau)
  ctx.fillStyle = colors.accent
  ctx.fill()
  ctx.strokeStyle = colors.paper
  ctx.lineWidth = 6
  ctx.stroke()
}

// The sleeve is a closed trefoil, printed in bands of sport colour proportional to moving time.
// Its depth-sorted back and front plates are rasterized once per season and palette.
interface KnotSlice {
  x: number
  y: number
  nx: number
  ny: number
  z: number
}
interface KnotPrint {
  layers: HTMLCanvasElement[]
  slices: KnotSlice[]
  palette: string
}
const knotPrints = new WeakMap<WrappedYear, KnotPrint>()

function printSleeve(year: WrappedYear, colors: WrappedPalette, palette: string): KnotPrint {
  const fraction = (sport: (typeof sports)[number]) =>
    year.seconds ? year.sports[sport].seconds / year.seconds : year.sports[sport].count / year.count
  const phase = -0.2 + fraction('run') * 0.4
  function point(t: number) {
    const x = Math.sin(t) + 2 * Math.sin(2 * t)
    const y = Math.cos(t) - 2 * Math.cos(2 * t)
    return { x: 540 + 154 * x, y: 368 + 95 * y - 15 * x, z: -Math.sin(3 * t + phase) }
  }
  const steps = 252
  const slices = Array.from({ length: steps + 1 }, (_, i) => {
    const t = (i * tau) / steps
    const p = point(t)
    const next = point(t + 0.001)
    const length = Math.hypot(next.x - p.x, next.y - p.y)
    const width = 53 + p.z * 17
    return { ...p, nx: (-(next.y - p.y) / length) * width, ny: ((next.x - p.x) / length) * width }
  })
  const bands = 19
  const sw = fraction('swim')
  const cycling = sw + fraction('bike')
  const sections = slices.slice(0, -1).map((p, i) => {
    const share = (i + 0.5) / steps
    const color = share < sw ? colors.swim : share < cycling ? colors.bike : colors.run
    return { p, q: slices[i + 1], color }
  })
  sections.sort((a, b) => a.p.z + a.q.z - b.p.z - b.q.z)
  const layers = [-1, 1].map(side => {
    const layer = document.createElement('canvas')
    layer.width = 1080
    layer.height = 645
    const ctx = layer.getContext('2d')
    if (!ctx) return layer
    ctx.lineWidth = 0.95
    ctx.lineJoin = 'round'
    for (const { p, q, color } of sections) {
      if ((p.z + q.z >= 0 ? 1 : -1) !== side) continue
      for (let i = 0; i < bands; i++) {
        // A cylinder foreshortens its outermost pinstripes.
        const left = -Math.cos((Math.PI * i) / bands)
        const right = -Math.cos((Math.PI * (i + 1)) / bands)
        ctx.fillStyle = ctx.strokeStyle = i % 3 === 0 ? colors.paper : color
        ctx.beginPath()
        ctx.moveTo(p.x + left * p.nx, p.y + left * p.ny)
        ctx.lineTo(q.x + left * q.nx, q.y + left * q.ny)
        ctx.lineTo(q.x + right * q.nx, q.y + right * q.ny)
        ctx.lineTo(p.x + right * p.nx, p.y + right * p.ny)
        ctx.closePath()
        ctx.fill()
        ctx.stroke()
      }
    }
    return layer
  })
  return { layers, slices, palette }
}

function sleeve(ctx: Canvas, year: WrappedYear, colors: WrappedPalette, phase: number) {
  const palette = [colors.paper, colors.swim, colors.bike, colors.run].join(';')
  let print = knotPrints.get(year)
  if (print?.palette !== palette) {
    print = printSleeve(year, colors, palette)
    knotPrints.set(year, print)
  }
  // On the back half of the knot the bead passes under the opaque front half.
  const slices = print.slices
  const at = phase * (slices.length - 1)
  const i = Math.floor(at)
  const p = slices[i],
    q = slices[i + 1]
  const mix = (from: number, to: number) => from + (at - i) * (to - from)
  const z = mix(p.z, q.z)
  for (const [side, layer] of print.layers.entries()) {
    ctx.drawImage(layer, 0, 0)
    if (z >= 0 === Boolean(side)) bead(ctx, mix(p.x, q.x), mix(p.y, q.y), 19 + 4 * z, colors)
  }
}

function breakers(ctx: Canvas, year: WrappedYear, colors: WrappedPalette, phase: number) {
  const swim = year.sports.swim
  const swell = 68 + Math.min(54, (27 * swim.km) / Math.max(1, swim.count))
  ctx.translate(540, 322)
  ctx.rotate(-0.28)
  for (let lane = -8; lane < 10; lane++) {
    const y = lane * 55
    ctx.beginPath()
    const start = -1040 + phase * 260
    ctx.moveTo(start, y)
    for (let x = start; x < 900; x += 260) {
      ctx.bezierCurveTo(x + 120, y, x + 64, y - swell, x + 147, y - swell)
      ctx.bezierCurveTo(x + 198, y - swell, x + 174, y, x + 260, y)
    }
    ctx.lineWidth = lane % 4 === 0 ? 31 : 20
    ctx.strokeStyle = lane % 4 === 0 ? colors.ink : colors.swim
    ctx.stroke()
  }
}

function bend(ctx: Canvas, year: WrappedYear, colors: WrappedPalette, phase: number) {
  const rotation = -0.22 - Math.min(year.sports.run.count, 300) / 1500
  ctx.translate(573, 332)
  ctx.rotate(rotation)
  ctx.scale(1.35, 1)
  for (let lane = 0; lane < 18; lane++) {
    const radius = 36 + lane * 19
    ctx.beginPath()
    ctx.moveTo(-900, -radius)
    ctx.lineTo(0, -radius)
    ctx.arc(0, 0, radius, -Math.PI / 2, Math.PI / 2)
    ctx.lineTo(-900, radius)
    ctx.strokeStyle = lane % 4 === 0 ? colors.ink : colors.run
    ctx.lineWidth = lane % 4 === 0 ? 16 : 11
    ctx.stroke()
    if (lane === 4 || lane === 8 || lane === 12) {
      const repeat = 330 + 8 * lane
      ctx.setLineDash([32, repeat - 32])
      ctx.lineDashOffset = -repeat * phase - lane * 7
      ctx.strokeStyle = colors.paper
      ctx.lineWidth = 4
      ctx.stroke()
      ctx.setLineDash([])
    }
  }
}

// Three strands exchange the foreground at every half turn. Mixed days tighten the braid.
function braid(ctx: Canvas, year: WrappedYear, colors: WrappedPalette, phase: number) {
  const pitch = 850 - 360 * (year.mixed / Math.max(1, year.days.length))
  ctx.translate(540, 322)
  ctx.rotate(-0.22)
  for (const front of [false, true]) {
    for (const [index, sport] of sports.entries()) {
      if (year.sports[sport].count === 0) continue
      for (let turn = -7; turn < 8; turn++) {
        if ((turn % 2 === 0) !== front) continue
        const path = new Path2D()
        for (let sample = 0; sample <= 60; sample++) {
          const angle = (turn + sample / 60) * Math.PI - Math.PI / 2 + (sample === 0 ? -0.008 : 0)
          const x = pitch * (angle / tau - index / 3 - phase)
          const y = 156 * Math.sin(angle)
          if (sample === 0) path.moveTo(x, y)
          else path.lineTo(x, y)
        }
        for (const { width, color } of [
          { width: 80, color: colors.ink },
          { width: 69, color: colors[sport] },
          { width: 44, color: colors.ink },
          { width: 35, color: colors[sport] },
          { width: 12, color: colors.ink },
        ]) {
          ctx.lineWidth = width
          ctx.strokeStyle = color
          ctx.stroke(path)
        }
      }
    }
  }
}

// One tile per active day, a column per week. The streak prints full size in sport colours,
// and the outline steps through it a day at a time.
function calendar(ctx: Canvas, year: WrappedYear, colors: WrappedPalette, phase: number) {
  const first = Date.UTC(year.year, 0, 1)
  const offset = (new Date(first).getUTCDay() + 6) % 7
  ctx.translate(540, 321)
  ctx.rotate(-0.2)
  ctx.transform(1, 0, -0.2, 1, 0, 0)
  const dayIndex = (date: string) => (Date.parse(date + 'T00:00:00Z') - first) / 86_400_000 + offset
  const firstWeek = Math.floor(dayIndex(year.first) / 7)
  const lastWeek = Math.floor(dayIndex(year.last) / 7)
  const width = Math.min(112, 935 / (lastWeek - firstWeek + 1))
  const middle = (firstWeek + lastWeek + 1) / 2
  const height = 56
  const tile = (index: number) => ({
    x: (Math.floor(index / 7) - middle) * width,
    y: ((index % 7) - 3.5) * height,
  })
  for (const day of year.days) {
    const { x, y } = tile(dayIndex(day.date))
    if (day.date < year.streak.start || day.date > year.streak.end) {
      ctx.fillStyle = colors.ink
      ctx.fillRect(x + width * 0.24, y + height * 0.24, width * 0.48, height * 0.48)
      continue
    }
    const total = day.swim + day.bike + day.run
    if (total === 0) {
      ctx.strokeStyle = colors.ink
      ctx.lineWidth = 2
      ctx.strokeRect(x + 1, y + 1, width - 5, height - 8)
      continue
    }
    let top = y
    for (const sport of sports) {
      const h = ((height - 6) * day[sport]) / total
      ctx.fillStyle = colors[sport]
      ctx.fillRect(x, top, width - 3, h)
      top += h
    }
  }
  const today = tile(dayIndex(year.streak.start) + Math.floor(phase * year.streak.count))
  ctx.strokeStyle = colors.ink
  ctx.lineWidth = 7
  ctx.strokeRect(today.x - 2, today.y - 2, width + 1, height - 2)
}

function parkLoop(ctx: Canvas, year: WrappedYear, colors: WrappedPalette, phase: number) {
  ctx.translate(540, 330)
  ctx.rotate(-0.48)
  const ridges = Math.max(5, Math.min(32, year.park.laps))
  const twist = year.park.visits / 80
  const point = (lap: number, angle: number) => {
    const size = 1 - (lap / ridges) * 0.85
    const ripple = 1 + 0.1 * Math.sin(3 * angle + twist) + 0.08 * Math.cos(2 * angle)
    return { x: size * 445 * Math.cos(angle) * ripple, y: size * 193 * Math.sin(angle) * ripple }
  }
  for (let lap = 0; lap < ridges; lap++) {
    ctx.beginPath()
    for (let sample = 0; sample < 180; sample++) {
      const { x, y } = point(lap, (sample * tau) / 180)
      ctx.lineTo(x, y)
    }
    ctx.closePath()
    ctx.strokeStyle = lap % 4 === 0 ? colors.ink : colors.bike
    ctx.lineWidth = lap % 4 === 0 ? 8 : 4
    ctx.stroke()
  }
  const rider = point(Math.floor(ridges / 2), phase * tau)
  bead(ctx, rider.x, rider.y, 14, colors)
}

// The disc is 24 hours. Its thick grooves are the share of them spent moving.
function dayDisc(ctx: Canvas, year: WrappedYear, colors: WrappedPalette, phase: number) {
  const day = year.days.find(({ date }) => date === year.peak.date)
  if (!day) return
  const lanes = 11
  const radius = (lane: number) => 250 - lane * 16.4
  ctx.translate(540, 322)
  ctx.rotate(-Math.PI / 2)
  ctx.fillStyle = colors.ink
  for (let hour = 0; hour < 24; hour++) {
    const major = hour % 6 === 0
    ctx.fillRect(266, major ? -5 : -2, major ? 34 : 18, major ? 10 : 4)
    ctx.rotate(tau / 24)
  }
  const groove = (from: number, to: number, color: string, width: number) => {
    ctx.strokeStyle = color
    ctx.lineWidth = width
    for (let lane = 0; lane < lanes; lane++) {
      ctx.beginPath()
      ctx.arc(0, 0, radius(lane), from, to)
      ctx.stroke()
    }
  }
  let start = 0
  for (const sport of sports) {
    const end = start + (tau * day[sport]) / 86_400
    if (end > start) groove(start, end, colors[sport], 11.4)
    start = end
  }
  groove(start, tau, colors.ink, 2)
  const angle = phase * tau
  const middle = radius((lanes - 1) / 2)
  bead(ctx, middle * Math.cos(angle), middle * Math.sin(angle), 19, colors)
}

export function drawWrappedArt(
  ctx: Canvas,
  kind: string,
  year: WrappedYear,
  colors: WrappedPalette,
  phase = 0,
): void {
  phase = ((phase % 1) + 1) % 1
  ctx.save()
  switch (kind) {
    case 'streak':
      calendar(ctx, year, colors, phase)
      break
    case 'swim':
      breakers(ctx, year, colors, phase)
      break
    case 'bike':
      drawBike(ctx, colors, phase)
      break
    case 'run':
      bend(ctx, year, colors, phase)
      break
    case 'park':
      parkLoop(ctx, year, colors, phase)
      break
    case 'peak':
      dayDisc(ctx, year, colors, phase)
      break
    case 'mix':
      braid(ctx, year, colors, phase)
      break
    default:
      sleeve(ctx, year, colors, phase)
  }
  ctx.restore()
}
