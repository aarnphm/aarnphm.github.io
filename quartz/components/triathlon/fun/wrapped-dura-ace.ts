import type { WrappedPalette } from './wrapped-art'
import { DURA_ACE_11_34 } from '../../../util/triathlon-gear-ratio/cassette-presets'

type Pen = CanvasRenderingContext2D
type Point = { x: number; y: number }
export const linkage = { x: 4.47, y: 4.85 }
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
    const h = n > 19 && n !== 27 && i % 7 === 3 ? 0.125 : 0.265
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

const carbon = '#24252a'
const alloy = '#bcbebf'
const facet = '#50525a'
const black = '#141517'
const bolt = 55 / 12.7
let laminate: Path2D | undefined
let twill: Path2D | undefined

// X-CarboRing EVO, 110 BCD. Two narrow windows and two wide ones leave
// the four offset lands on the carbon plate. The 40T shows through them.
function carbonPlate(ctx: Pen) {
  if (!laminate || !twill) {
    laminate = new Path2D()
    laminate.arc(0, 0, 7.76, 0, tau)
    const aperture = new Path2D(
      'M0 -6.25Q1.89 -6.25 2.12 -5.58Q2.26 -5.26 1.36 -3.74L2.04 -3.12L2.84 -2.6L3.73 -3.41Q4.21 -3.81 5.06 -3.61C6.61 -2.07 6.61 2.07 5.06 3.61Q4.21 3.81 3.73 3.41L2.84 2.6L2.04 3.12L1.36 3.74Q2.26 5.26 2.12 5.58Q1.89 6.25 0 6.25Q-1.89 6.25 -2.12 5.58Q-2.26 5.26 -1.36 3.74L-2.04 3.12L-2.84 2.6L-3.73 3.41Q-4.21 3.81 -5.06 3.61C-6.61 2.07 -6.61 -2.07 -5.06 -3.61Q-4.21 -3.81 -3.73 -3.41L-2.84 -2.6L-2.04 -3.12L-1.36 -3.74Q-2.26 -5.26 -2.12 -5.58Q-1.89 -6.25 0 -6.25Z',
    )
    laminate.addPath(aperture)
    twill = new Path2D()
    for (let i = -34; i <= 34; i++) {
      const x = i * 0.236
      for (let j = -9; j < 9; j++) {
        const y = (4 * j + ((i + 36) % 4)) * 0.236
        if (x * x + y * y > 70 || x * x + y * y < 12) continue
        twill.moveTo(x, y)
        twill.lineTo(x, y + 0.434)
      }
    }
  }
  ctx.save()
  ctx.fillStyle = carbon
  ctx.fill(laminate, 'evenodd')
  ctx.strokeStyle = alloy
  ctx.lineWidth = 0.072
  ctx.stroke(laminate)
  ctx.clip(laminate, 'evenodd')
  ctx.rotate(0.39)
  ctx.lineCap = 'butt'
  ctx.lineWidth = 0.18
  ctx.strokeStyle = '#404149'
  ctx.stroke(twill)
  ctx.restore()
}

export function chainset(ctx: Pen, c: WrappedPalette, big: number, small: number, angle: number) {
  ctx.save()
  ctx.rotate(angle)
  ctx.save()
  ctx.beginPath()
  ctx.arc(0, 0, 5.46, 0, tau)
  ctx.rect(-10, -10, 20, 20)
  ctx.clip('evenodd')
  cog(ctx, big, facet, c.ink)
  disc(ctx, 8.12, black, alloy, 0.044)
  disc(ctx, 7.91, carbon, c.bike, 0.046)
  // Recessed inner ring, raised carbon plate and its shift pins.
  cog(ctx, small, alloy, black)
  disc(ctx, 5.96, facet, black)
  disc(ctx, 5.49, black, alloy, 0.08)
  ctx.restore()
  carbonPlate(ctx)
  for (let i = 0; i < 18; i++) {
    ctx.rotate(tau / 18)
    ctx.save()
    ctx.translate(7.64, 0)
    disc(ctx, 0.208, black)
    disc(ctx, 0.133, c.bike)
    disc(ctx, 0.066, facet)
    ctx.restore()
  }
  for (const degrees of [55, 125, 235, 305]) {
    ctx.save()
    ctx.rotate((degrees * Math.PI) / 180)
    part(
      ctx,
      'M-.46 -.9Q1.5 -1.17 2.45 -.99L4.7 -.62Q5.06 -.1 4.86 .51L2.65 .83L.28 1.19Z',
      black,
      alloy,
      0.07,
    )
    part(ctx, 'M.67 -.93L2.36 -.86L4.57 -.51L2.47 -.53L1.23 -.26Z', facet)
    part(ctx, 'M1.08 .9L2.18 .54L3.78 .54L2.25 .74Z', c.bike)
    ctx.translate(bolt, 0)
    disc(ctx, 0.461, black, facet, 0.055)
    disc(ctx, 0.32, alloy)
    part(ctx, 'M-.193 0L-.096 -.167H.096L.193 0L.096 .167H-.096Z', black)
    ctx.restore()
  }
  disc(ctx, 1.58, carbon, alloy, 0.075)
  disc(ctx, 1.22, facet, black)
  disc(ctx, 1, black, alloy)
  disc(ctx, 0.79, c.paper, facet)
  ctx.restore()
}

export function jockey(ctx: Pen, c: WrappedPalette, n: number, angle: number) {
  const r = pitchRadius(n)
  ctx.save()
  ctx.rotate(angle)
  cog(ctx, n, carbon, c.ink, 0.068)
  disc(ctx, r - 0.41, c.paper, alloy, 0.048)
  ctx.scale(r, r)
  for (let i = 0; i < 5; i++) {
    ctx.rotate(tau / 5)
    part(
      ctx,
      'M.12 -.095Q.28 -.05 .43 -.073L.73 -.115Q.88 -.129 .89 -.26L.91 .1Q.85 .012 .71 .028L.38 .098Q.21 .131 .12 .25Z',
      carbon,
      alloy,
      0.018,
    )
    part(ctx, 'M.29 -.048L.79 -.102L.38 -.01Z', c.bike)
  }
  disc(ctx, 0.267, black, alloy, 0.02)
  ctx.restore()
}

export function derailleur(
  ctx: Pen,
  c: WrappedPalette,
  mount: Point,
  guide: Point,
  tension: Point,
) {
  const { ink, bike, swim } = c
  ctx.save()
  ctx.translate(guide.x, guide.y)
  ctx.rotate(-Math.atan2(tension.x - guide.x, tension.y - guide.y))
  const length = Math.hypot(tension.x - guide.x, tension.y - guide.y)
  // RS: the outboard rib flares into an open guard around the tension wheel.
  ctx.translate(0, length)
  part(
    ctx,
    'M-1.65 -6.56Q-1.97 -8.24 .07 -8.44L1.03 -8.45Q1.77 -8.27 1.78 -7.38C2.06 -3.41 2.05 .11 1.76 3.08Q.55 3.64 -1.06 3.36L-4.19 1.74Q-4.61 1.42 -4.1 1.04L-.51 -.56Q.26 -.99 .28 -1.89L.05 -5.21Q-1.43 -5.77 -1.65 -6.56Z M-3.36 1.39L-.54 2.82Q.26 3 1.03 2.71L.99 .89Q.92 .25 .28 .36Q-.86 .35 -3.36 1.39Z',
    carbon,
    ink,
    0.088,
  )
  part(
    ctx,
    'M1.12 -8.24Q1.57 -7.86 1.59 -6.67Q1.83 -1.4 1.59 2.94L1.17 2.72L1.34 -1.69Z M-4 1.38L-.31 3.13L-1.03 3.12Z',
    facet,
  )
  part(ctx, 'M.25 -5.65Q1.1 -.39 -.91 -.29L-3.94 1.17L-.48 -.58Q.5 -1.08 .25 -5.65Z', bike)
  part(ctx, 'M-3.86 1.61L-2.73 2.07L-1.66 2.72Z M1.43 1.46L1.56 -.01L1.48 2.34Z', swim)
  disc(ctx, 0.53, black, alloy, 0.06)
  disc(ctx, 0.34, bike)
  part(ctx, 'M-.2 0L-.1 -.173H.1L.2 0L.1 .173H-.1Z', black)
  ctx.restore()
  // The Super Record motor pivots on the hanger. Draw the two links in the
  // knuckle's coordinate system so the lower bearing follows the guide axle.
  ctx.save()
  ctx.translate(mount.x, mount.y)
  ctx.rotate(Math.atan2(guide.y - mount.y, guide.x - mount.x) - Math.atan2(linkage.y, linkage.x))
  // Battery shoe, latch and the inner arm of the parallelogram.
  part(
    ctx,
    'M-2.33 2.14L.81 1.93L1.76 2.96L2.11 4.52L1.65 5.18L-1.62 4.05L-2.48 3.31Z',
    black,
    ink,
    0.082,
  )
  part(ctx, 'M-1.2 3.28L1.88 4.46L1.59 4.99L-1.42 3.94Z', carbon)
  part(ctx, 'M-.9 3.55L1.15 4.49L.73 4.46Z M-1.77 3.06L-1.93 3.54L-1.52 3.75L-1.41 3.27Z', bike)
  part(
    ctx,
    'M-.86 2.71L.06 2.24L4.14 3.24L4.93 4.48L4.47 5.29L3.7 5.12L-.67 3.36Z',
    carbon,
    bike,
    0.08,
  )
  part(ctx, 'M.08 2.75L3.78 4.4L2.23 3.25Z', facet)
  // Curved motor shell and polished outer link.
  part(
    ctx,
    'M.28 -.81C-1.48 -.94 -3.83 .23 -3.73 2.26L-3.52 2.89L-2.63 3.54L-1.8 2.9L-.43 1.54L.92 .29Z',
    carbon,
    ink,
    0.095,
  )
  part(
    ctx,
    'M-3.46 2.11Q-3.44 1.26 -2.63 .62L-1.63 1.64L-2.96 2.33Z M-2.19 .32Q-1.49 -.32 -.25 -.52L-.47 .77L-1.47 1.46Z',
    facet,
  )
  part(ctx, 'M-2.61 .43Q-1.77 -.22 -.63 -.39L-1.98 .16L-1.52 1.31Z', bike)
  part(
    ctx,
    'M-2.94 2.09Q-1.22 1.81 -.41 .79L.68 1.38L2.91 1.76L4.18 2.77L5.3 4.6L4.71 5.54L3.68 5.19L3.27 4L2.18 3.05L-2.37 3.11Q-3.21 2.94 -2.94 2.09Z',
    carbon,
    ink,
    0.09,
  )
  part(
    ctx,
    'M-2.59 2.31L-.47 1.18L.26 1.52L2.81 1.97L3.84 2.75L3.14 3.31L2.36 2.77L-2.37 2.84Z',
    facet,
  )
  part(ctx, 'M-.62 1.59L2.81 2.2L2.43 2.33Z M3.44 3.5L4.03 3.08L4.71 4.49Z', alloy)
  part(ctx, 'M2.86 2.33L3.55 2.81L3.12 3.13Z M-1.76 3.43L-1.04 3.73L-1.13 3.8Z', swim)
  for (const [x, y, r] of [
    [0, 0, 0.81],
    [-2.56, 2.62, 0.3],
    [3.51, 3.16, 0.32],
    [linkage.x, linkage.y, 0.69],
  ]) {
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(r, r)
    disc(ctx, 1, black, alloy, 0.12)
    disc(ctx, 0.69, facet, black)
    disc(ctx, 0.52, bike)
    part(ctx, 'M-.35 0L-.175 -.303H.175L.35 0L.175 .303H-.175Z', black)
    ctx.restore()
  }
  ctx.restore()
}
