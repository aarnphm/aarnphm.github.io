import type { WrappedPalette } from './wrapped-art'
import { part, cassette, chainset, derailleur, jockey, pitchRadius } from './wrapped-dura-ace'

type Pen = CanvasRenderingContext2D
const tau = 2 * Math.PI
const big = 54,
  small = 40
const pitch = 12.7
const links = 114
const travelPerLoop = 2 * big
// S5 SN170, size 56. Render the frame in mm and the chain in half-inch pitches.
const drop = 72
const reach = Math.sqrt(405 ** 2 - drop ** 2)
const wheel = (x: number, y: number, teeth: number) => ({ x, y, teeth, r: pitchRadius(teeth) })
const front = wheel(reach / pitch, drop / pitch, big)
const rear = wheel(0, 0, 27)
const guide = wheel(1, 7.2, -11)
const cage = 7.2

function circuit(tilt: number) {
  const tension = wheel(guide.x + cage * Math.sin(tilt), guide.y + cage * Math.cos(tilt), 11)
  const wheels = [front, tension, guide, rear]
  // A common tangent touches the two pitch circles on the same side except
  // on the two runs into and out of the guide pulley.
  const runs = wheels.map(({ x, y, r }, i) => {
    const next = wheels[(i + 1) % wheels.length]
    const dx = next.x - x
    const dy = next.y - y
    const length = Math.sqrt(dx * dx + dy * dy - (r - next.r) ** 2)
    const theta = Math.atan2(dy, dx) + Math.atan2(r - next.r, length)
    return { theta, length }
  })
  let total = 0
  const sections = wheels.map(({ x, y, r, teeth }, i) => {
    const { theta, length } = runs[i]
    const incoming = runs[(i + runs.length - 1) % runs.length].theta
    const step = tau / teeth
    const start = incoming - (Math.sign(r) * Math.PI) / 2
    const wrap = ((tau + Math.sign(r) * (theta - incoming)) % tau) / Math.abs(step)
    const offset = total
    total += wrap + length
    const exitX = x + r * Math.sin(theta)
    const exitY = y - r * Math.cos(theta)
    const angle = (pitch: number) => start + step * (pitch - offset)
    return {
      x,
      y,
      teeth,
      angle,
      offset,
      roller(pitch: number) {
        const straight = pitch - offset - wrap
        if (straight >= 0)
          return { x: exitX + straight * Math.cos(theta), y: exitY + straight * Math.sin(theta) }
        const a = angle(pitch)
        return { x: x + Math.abs(r) * Math.cos(a), y: y + Math.abs(r) * Math.sin(a) }
      },
    }
  })
  return { sections, total }
}

// Chainstay length is fixed. Pivot the cage until the four tangent runs
// and four wraps use a whole number of inner/outer link pairs.
function route() {
  let low = 0,
    high = Math.PI / 2
  for (let i = 0; i < 32; i++) {
    const angle = (low + high) / 2
    if (circuit(angle).total > links) low = angle
    else high = angle
  }
  return circuit(low).sections
}
const sections = route()
const [crank, lower, upper, sprocket] = sections

let plate: Path2D | undefined
function chain(ctx: Pen, c: WrappedPalette, travel: number) {
  plate ??= new Path2D(
    'M0 -.297C.23 -.297 .29 -.122 .5 -.122S.77 -.297 1 -.297A.297 .297 0 0 1 1 .297C.77 .297 .71 .122 .5 .122S.23 .297 0 .297A.297 .297 0 0 1 0 -.297Z',
  )
  const pins = Array.from({ length: links }, (_, i) => {
    const pitch = (i + travel) % links
    const section = sections.findLast(part => part.offset <= pitch) ?? crank
    return section.roller(pitch)
  })
  ctx.strokeStyle = c.paper
  ctx.lineWidth = 0.068
  for (let side = 0; side < 2; side++) {
    ctx.fillStyle = side ? c.ink : c.bike
    for (let i = side; i < links; i += 2) {
      const p = pins[i],
        q = pins[(i + 1) % links]
      ctx.save()
      ctx.translate(p.x, p.y)
      ctx.rotate(Math.atan2(q.y - p.y, q.x - p.x))
      ctx.scale(Math.hypot(q.x - p.x, q.y - p.y), 1)
      ctx.fill(plate)
      ctx.stroke(plate)
      ctx.restore()
    }
  }
  for (const [i, p] of pins.entries()) {
    ctx.beginPath()
    ctx.arc(p.x, p.y, 0.188, 0, tau)
    ctx.fillStyle = c.paper
    ctx.fill()
    ctx.beginPath()
    ctx.arc(p.x, p.y, 0.095, 0, tau)
    // Six divides both the chain and the travel in one animation loop.
    ctx.fillStyle = i % 6 === 0 ? c.accent : c.ink
    ctx.fill()
  }
}

// DRH-897: the hollow bridge locates the upper knuckle below and behind the axle.
function hanger(ctx: Pen, c: WrappedPalette) {
  ctx.save()
  ctx.scale(1 / pitch, 1 / pitch)
  part(
    ctx,
    'M-16 0Q-14 -18 8 -12L19 6L10 13Q0 14 -9 24L-30 39L-37 45L-45 49Q-59 45 -53 32L-48 27L-34 21Q-17 15 -16 0Z M-32 32L-14 21L-18 14L-38 26Z',
    c.paper,
    c.ink,
    1.3,
  )
  part(ctx, 'M-15 25L-28 33L-31 37L-21 30Z', c.bike)
  ctx.restore()
}

export function drive(ctx: Pen, c: WrappedPalette, phase: number) {
  const travel = (phase % 1) * travelPerLoop
  const angle = crank.angle(travel)
  ctx.save()
  ctx.scale(pitch, pitch)
  ctx.lineJoin = 'round'
  ctx.lineCap = 'round'
  // The 30 and 34 sit behind the 27. Only the smaller cogs overlap the
  // outer link plates. One pitch sets both the roller and its tooth valley.
  cassette(ctx, c, rear.teeth, sprocket.angle(travel), 'inboard')
  ctx.save()
  ctx.translate(crank.x, crank.y)
  chainset(ctx, c, big, small, angle)
  ctx.restore()
  for (const pulley of [upper, lower]) {
    ctx.save()
    ctx.translate(pulley.x, pulley.y)
    jockey(ctx, c, Math.abs(pulley.teeth), pulley.angle(travel))
    ctx.restore()
  }
  chain(ctx, c, travel)
  cassette(ctx, c, rear.teeth, sprocket.angle(travel), 'outboard')
  hanger(ctx, c)
  derailleur(ctx, c, guide, lower)
  ctx.restore()
}
