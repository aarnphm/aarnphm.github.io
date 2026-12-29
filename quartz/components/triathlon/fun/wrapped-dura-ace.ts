import type { WrappedPalette } from './wrapped-art'
import { DURA_ACE_11_34 } from '../../../util/triathlon-gear-ratio/cassette-presets'

type Pen = CanvasRenderingContext2D
type Point = { x: number; y: number }
const tau = 2 * Math.PI
export const pitchRadius = (teeth: number) => 0.5 / Math.sin(Math.PI / teeth)
const shapes = new Map<string, Path2D>()

export function part(ctx: Pen, d: string, fill: string, stroke = '', width = 0.08) {
  let shape = shapes.get(d)
  if (!shape) {
    shape = new Path2D(d)
    shapes.set(d, shape)
  }
  if (fill) {
    ctx.fillStyle = fill
    ctx.fill(shape, 'evenodd')
  }
  if (stroke) {
    ctx.strokeStyle = stroke
    ctx.lineWidth = width
    ctx.stroke(shape)
  }
}
export function disc(ctx: Pen, r: number, fill: string, stroke = '', width = 0.06) {
  ctx.beginPath()
  ctx.arc(0, 0, r, 0, tau)
  ctx.fillStyle = fill
  ctx.fill()
  if (stroke) {
    ctx.lineWidth = width
    ctx.strokeStyle = stroke
    ctx.stroke()
  }
}

// Hollow, slightly swept tooth tips. The root at zero radians is a roller
// seat. All the sprockets rotate on one carrier with fixed shift-ramp offsets.
const cluster = DURA_ACE_11_34.cogs.toReversed()
const teeth = new Map<number, Path2D>()
function profile(n: number) {
  const cached = teeth.get(n)
  if (cached) return cached
  const shape = new Path2D()
  const radius = pitchRadius(n)
  // Mill the valley around each roller centre. Adjacent rollers are one
  // pitch apart by chord, including on the small guide and tension pulleys.
  const seat = 0.31
  for (let i = 0; i < n; i++) {
    const a = (i * tau) / n,
      b = ((i + 1) * tau) / n
    const x = radius * Math.cos(a),
      y = radius * Math.sin(a)
    const start = a + Math.PI + 0.5 * Math.PI - 0.2
    const end = a + 0.5 * Math.PI + 0.2
    if (!i) shape.moveTo(x + seat * Math.cos(start), y + seat * Math.sin(start))
    shape.arc(x, y, seat, start, end, true)
    const h = n > 11 && n !== 27 && i % 7 === 3 ? 0.125 : 0.265
    const tip = (frac: number, height: number) => {
      const at = a + (b - a) * frac
      shape.lineTo((radius + height) * Math.cos(at), (radius + height) * Math.sin(at))
    }
    tip(0.399, h - 0.045)
    tip(0.46, h)
    tip(0.551, h)
    tip(0.62, h - 0.08)
  }
  shape.closePath()
  teeth.set(n, shape)
  return shape
}
function cog(ctx: Pen, n: number, face: string, edge: string, weight = 0.055) {
  const p = profile(n)
  ctx.fillStyle = face
  ctx.fill(p)
  ctx.strokeStyle = edge
  ctx.lineWidth = weight
  ctx.stroke(p)
}

export function cassette(
  ctx: Pen,
  c: WrappedPalette,
  selected: number,
  angle: number,
  side: 'inboard' | 'outboard',
) {
  const { ink, paper, bike, swim } = c
  ctx.save()
  ctx.rotate(angle)
  for (const n of cluster) {
    if (n < selected !== (side === 'outboard')) continue
    const r = pitchRadius(n)
    ctx.save()
    if (n !== selected) ctx.rotate(((((n * 7) % 11) / 11) * tau) / n + n * 0.134)
    const face = n === selected ? swim : n === 30 || n === 21 ? bike : ink
    cog(ctx, n, face, paper, 0.045)
    if (n >= 21) {
      disc(ctx, r - 0.435, paper, face, 0.04)
      const holes = 5
      for (let i = 0; i < holes; i++) {
        ctx.rotate(tau / holes)
        ctx.beginPath()
        ctx.arc(0, 0, r - 0.28, 0.04, 0.36)
        ctx.strokeStyle = paper
        ctx.lineWidth = 0.086
        ctx.stroke()
        ctx.beginPath()
        ctx.arc(r - 0.285, 0, 0.069, 0, tau)
        ctx.fillStyle = paper
        ctx.fill()
        ctx.beginPath()
        ctx.arc(0, 0, r - 0.24, 0.6, 0.91)
        ctx.lineWidth = 0.04
        ctx.stroke()
      }
    }
    ctx.restore()
  }
  if (side === 'outboard') {
    disc(ctx, 1.45, paper, ink)
    disc(ctx, 1.355, paper, ink, 0.038)
  }
  ctx.restore()
}

export function chainset(ctx: Pen, c: WrappedPalette, big: number, small: number, angle: number) {
  const { ink, paper, bike } = c
  ctx.save()
  ctx.rotate(angle)
  cog(ctx, big, bike, paper)
  disc(ctx, 8.06, paper, ink, 0.08)
  disc(ctx, 7.7, bike)
  disc(ctx, 7.55, paper)
  // Through the four windows in the outer ring, the 40T tooth tips are visible.
  cog(ctx, small, ink, paper)
  disc(ctx, 5.72, paper, ink, 0.09)
  for (const a of [-0.01, 1.53, 3.37, 4.56]) {
    ctx.save()
    ctx.rotate(a)
    part(
      ctx,
      'M-.52 -.95Q1.84 -1.63 3.4 -1.08C4.92 -.64 5.78 -1.39 6.56 -2.53L6.98 .61Q5.27 .65 4.16 .91Q2.94 1.51 -.12 1.53Z',
      paper,
      ink,
      0.089,
    )
    part(ctx, 'M.28 -.87Q2.69 -1.32 4.03 -.8L6.54 -1.86L4.45 -.34L1.79 -.48Z', bike)
    part(ctx, 'M.74 1.15L4.47 .32L5.53 .35L4.37 .49Z', ink)
    ctx.translate(4.34, 0)
    disc(ctx, 0.41, paper, ink, 0.074)
    disc(ctx, 0.23, ink)
    disc(ctx, 0.117, paper)
    ctx.restore()
  }
  disc(ctx, 1.65, paper, ink, 0.1)
  disc(ctx, 1.23, bike)
  disc(ctx, 0.98, paper, ink)
  disc(ctx, 0.76, paper, bike)
  ctx.restore()
}

export function jockey(ctx: Pen, c: WrappedPalette, n: number, angle: number) {
  ctx.save()
  ctx.rotate(angle)
  cog(ctx, n, c.ink, c.paper)
  disc(ctx, 1.39, c.paper)
  for (let i = 0; i < n; i++) {
    ctx.rotate(tau / n)
    part(ctx, 'M.59 -.17L1.27 -.18L1.19 .24L.65 .19Z', c.ink)
  }
  disc(ctx, 0.78, c.ink)
  ctx.restore()
}

export function derailleur(ctx: Pen, c: WrappedPalette, guide: Point, tension: Point) {
  const { paper, ink, bike, swim } = c
  ctx.save()
  ctx.translate(guide.x, guide.y)
  ctx.rotate(-Math.atan2(tension.x - guide.x, tension.y - guide.y))
  const length = Math.hypot(tension.x - guide.x, tension.y - guide.y)
  ctx.scale(1, length / 7.2)
  part(
    ctx,
    'M-.66 -.28Q.1 -1.03 .91 -.17C1.82 .73 1.34 2.32 1.15 3.19L.74 7.29Q.51 8.22 -.55 7.86Q-1.21 7.61 -.98 6.28L-.81 3.97Q-.97 1.44 -.66 -.28Z M-.17 1.35Q.34 .97 .6 1.35L.1 5.19Q-.06 5.58 -.49 5.23Z',
    paper,
    ink,
    0.12,
  )
  part(ctx, 'M1.11 1.18L.71 4.9L.57 3.45Z M-.67 5.64L-.3 5.98L-.89 6.71Z', swim)
  ctx.translate(0, 7.2)
  disc(ctx, 0.54, paper, ink, 0.1)
  disc(ctx, 0.28, ink)
  disc(ctx, 0.16, paper)
  ctx.restore()
  // The upper knuckle seats on the direct-mount hanger.
  part(
    ctx,
    'M-3.36 2.19Q-4.32 2.11 -4.61 3.04L-5.06 5.05Q-5.27 5.86 -4.3 6.27L-2.05 6.38L-1.06 5.06L-1.68 3.75Z',
    paper,
    ink,
    0.12,
  )
  part(
    ctx,
    'M-4.39 3.26L-4.77 5.14L-4.12 5.5L-3.84 3.09Z M-3.43 2.99L-2.77 2.9L-1.96 4.46L-2.57 4.32Z',
    swim,
  )
  part(ctx, 'M-2.86 3.44L-.1 5.38L.54 6.9L-2.76 5.71Z', ink, paper, 0.12)
  part(
    ctx,
    'M-3.23 4.31L-1.06 4.53L1.63 6.16Q2.28 6.76 1.81 7.45L.74 8.06L-3.5 6.16L-4.29 5.08Z',
    paper,
    ink,
    0.13,
  )
  part(
    ctx,
    'M-3.79 5.05L-2.82 4.65L-1.24 4.78L1.49 6.35L.51 6.16L-1.92 5.04Z M-3.29 5.94L.28 7.04L.71 7.68Z',
    bike,
  )
  part(ctx, 'M-3.34 5.23L-.68 6.24L.23 6.94L-2.97 5.82Z', swim)
  for (const { x, y } of [{ x: -3.47, y: 3.1 }, guide]) {
    ctx.save()
    ctx.translate(x, y)
    disc(ctx, 0.63, paper, ink, 0.1)
    disc(ctx, 0.37, bike)
    part(ctx, 'M-.24 0L-.12 -.208H.12L.24 0L.12 .208H-.12Z', paper)
    ctx.restore()
  }
}
