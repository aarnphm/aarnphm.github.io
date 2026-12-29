import type { WrappedPalette } from './wrapped-art'
import { DURA_ACE_11_34 } from '../../../util/triathlon-gear-ratio/cassette-presets'
import {
  linkage,
  part,
  cassette,
  chainset,
  derailleur,
  jockey,
  pitchRadius,
} from './wrapped-dura-ace'

type Pen = CanvasRenderingContext2D
const tau = 2 * Math.PI
export const outerRing = 54
const small = 40
export const rearCogs = DURA_ACE_11_34.cogs
export const initialGear = rearCogs.indexOf(27)
const pitch = 12.7
const links = 116
const travelPerLoop = 2 * outerRing
// S5 SN170, size 56. Render the frame in mm and the chain in half-inch pitches.
const drop = 72
const reach = Math.sqrt(405 ** 2 - drop ** 2)
const wheel = (x: number, y: number, teeth: number) => ({ x, y, teeth, r: pitchRadius(teeth) })
const front = wheel(reach / pitch, drop / pitch, outerRing)
const mount = { x: -3.47, y: 3.1 }
const arm = Math.hypot(linkage.x, linkage.y)
const cage = 6.85

type Wheel = ReturnType<typeof wheel>
function circuit(tilt: number, rear: Wheel, guide: Wheel) {
  const tension = wheel(guide.x + cage * Math.sin(tilt), guide.y + cage * Math.cos(tilt), 19)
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
function route(teeth: number, guideTeeth = teeth) {
  const rear = wheel(0, 0, teeth)
  // Follow the cassette incline at a constant guide gap. The knuckle stays
  // on the hanger, so the upper pulley travels on a circular arc.
  const y = pitchRadius(guideTeeth) + pitchRadius(13) + 1.55
  const guide = wheel(mount.x + Math.sqrt(arm ** 2 - (y - mount.y) ** 2), y, -13)
  let low = -Math.PI / 4,
    high = Math.PI / 2
  for (let i = 0; i < 32; i++) {
    const angle = (low + high) / 2
    if (circuit(angle, rear, guide).total > links) low = angle
    else high = angle
  }
  return circuit(low, rear, guide).sections
}
const indexed = rearCogs.map(teeth => route(teeth))
function pathAt(gear: number) {
  if (Number.isInteger(gear)) return indexed[gear]
  // The linkage sweeps continuously; the chain engages a real sprocket
  // on either side of the shift, never a fractional number of teeth.
  const i = Math.floor(gear)
  const guide = rearCogs[i] + (gear - i) * (rearCogs[i + 1] - rearCogs[i])
  return route(rearCogs[Math.round(gear)], guide)
}

let plate: Path2D | undefined
function chain(ctx: Pen, c: WrappedPalette, travel: number, sections: ReturnType<typeof route>) {
  plate ??= new Path2D(
    'M0 -.297C.23 -.297 .29 -.122 .5 -.122S.77 -.297 1 -.297A.297 .297 0 0 1 1 .297C.77 .297 .71 .122 .5 .122S.23 .297 0 .297A.297 .297 0 0 1 0 -.297Z',
  )
  const pins = Array.from({ length: links }, (_, i) => {
    const pitch = (i + travel) % links
    const section = sections.findLast(part => part.offset <= pitch) ?? sections[0]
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
    // Four divides both the chain length and the travel in one film.
    ctx.fillStyle = i % 4 === 0 ? c.accent : c.ink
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

export function drive(ctx: Pen, c: WrappedPalette, phase: number, gear = initialGear) {
  const sections = pathAt(gear)
  const [crank, lower, upper, sprocket] = sections
  const travel = phase * travelPerLoop
  const angle = crank.angle(travel)
  ctx.save()
  ctx.scale(pitch, pitch)
  ctx.lineJoin = 'round'
  ctx.lineCap = 'round'
  // Smaller cogs occlude the chain. The roller and tooth valley share one phase.
  cassette(ctx, c, sprocket.teeth, sprocket.angle(travel), 'inboard')
  ctx.save()
  ctx.translate(crank.x, crank.y)
  chainset(ctx, c, outerRing, small, angle)
  ctx.restore()
  for (const pulley of [upper, lower]) {
    ctx.save()
    ctx.translate(pulley.x, pulley.y)
    jockey(ctx, c, Math.abs(pulley.teeth), pulley.angle(travel))
    ctx.restore()
  }
  chain(ctx, c, travel, sections)
  cassette(ctx, c, sprocket.teeth, sprocket.angle(travel), 'outboard')
  hanger(ctx, c)
  derailleur(ctx, c, mount, upper, lower)
  ctx.restore()
}
