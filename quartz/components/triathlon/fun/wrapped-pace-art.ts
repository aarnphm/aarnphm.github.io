import type { WrappedPalette } from './wrapped-art'

type Pen = CanvasRenderingContext2D
const tau = 2 * Math.PI

// A plated racer drawn from the side profile of the Cloudboom Strike, without its marks.
const upper =
  'M39 151 Q42 112 45 72 L49 44 L62 43 Q74 57 90 63 Q108 71 128 69 Q150 65 168 52 L200 43 Q240 58 286 75 Q314 88 338 95 Q372 103 408 107 Q452 115 473 131 Q482 146 472 163 Q440 182 391 191 Q350 200 316 196 Q262 190 217 180 Q160 165 117 160 Z'
const midsole =
  'M33 146 Q76 152 117 160 Q168 170 217 180 Q270 193 316 197 Q354 200 391 188 Q438 178 470 156 L481 142 Q487 166 471 187 Q446 217 398 229 Q334 241 271 234 L238 227 Q214 236 172 236 Q112 238 63 221 L13 201 L25 187 L17 181 Z'

function flat(
  ctx: Pen,
  c: WrappedPalette,
  foam: string,
  line: string,
  color: string,
  trim: string,
) {
  const panel = (outline: string, fill: string, weight = 4, edge = c.ink) => {
    const shape = new Path2D(outline)
    ctx.fillStyle = fill
    ctx.fill(shape)
    ctx.lineWidth = weight
    ctx.strokeStyle = edge
    ctx.stroke(shape)
  }
  const stroke = (outline: string, paint: string, weight: number) => {
    ctx.lineWidth = weight
    ctx.strokeStyle = paint
    ctx.stroke(new Path2D(outline))
  }
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'

  // A margin of paper keeps the second shoe clear of the first.
  for (const edge of [upper, midsole]) stroke(edge, c.paper, 22)

  // The far side of the collar and the tongue stand behind the throat.
  panel('M58 46 Q84 50 112 50 Q144 48 172 42 L168 74 L92 74 Z', line, 4, line)
  panel('M164 58 L166 36 L185 17 Q202 24 219 38 L262 66 L250 80 Z', foam, 4, line)
  ctx.fillStyle = line
  for (const [x, y] of [
    [181, 29],
    [190, 32],
    [199, 36],
    [178, 38],
    [187, 41],
  ]) {
    ctx.beginPath()
    ctx.arc(x, y, 1.7, 0, tau)
    ctx.fill()
  }
  panel(upper, color, 6, line)

  ctx.save()
  ctx.clip(new Path2D(upper))
  // Mesh windows run parallel to the lacing, then again across the toe.
  ctx.fillStyle = trim
  const weave = (x: number, y: number, rows: number, cols: number, w: number) => {
    const h = w * 0.46
    for (let row = 0; row < rows; row++)
      for (let col = 0; col < cols - row; col++) {
        const left = x + col * w * 1.5 - row * w * 0.72
        const top = y + col * w * 0.42 + row * h * 1.75
        ctx.beginPath()
        ctx.moveTo(left, top)
        ctx.lineTo(left + w, top + w * 0.28)
        ctx.lineTo(left + w - h * 0.8, top + w * 0.28 + h)
        ctx.lineTo(left - h * 0.8, top + h)
        ctx.fill()
      }
  }
  weave(184, 86, 4, 7, 16)
  weave(392, 122, 3, 6, 8.5)
  // A welded rand wraps the heel and tapers out under the midfoot.
  panel('M30 116 Q88 126 138 134 Q190 146 262 192 L262 210 H30 Z', trim, 4, line)
  // The eyestay follows the throat down to the vamp.
  panel('M150 62 L200 36 Q250 54 292 72 L342 94 L326 113 Q262 96 204 76 L166 74 Z', trim, 4, line)
  ctx.restore()
  stroke(upper, line, 6)
  panel('M46 42 L62 40 L60 71 L43 73 Z', trim, 4, line)

  for (const [x, y, dx, dy] of [
    [322, 103, -22, -20],
    [294, 95, -20, -25],
    [264, 86, -20, -28],
    [235, 77, -20, -31],
    [208, 68, -17, -31],
  ]) {
    const lace = `M${x} ${y} Q${x + 5} ${y + dy * 0.7} ${x + dx} ${y + dy}`
    stroke(lace, line, 12)
    stroke(lace, foam, 6.5)
  }

  panel(midsole, foam, 6, line)
  // The heel splits into an upper wedge and a lower pod, with hollow slots through the seam.
  stroke('M25 187 Q78 194 128 207 Q186 219 238 227', line, 4)
  stroke('M27 164 Q88 172 138 184 Q182 195 220 201', line, 2.5)
  for (const [x, y] of [
    [64, 191],
    [120, 203],
    [178, 215],
  ])
    panel(`M${x} ${y} l27 6 l-5 7 l-27 -6 Z`, line, 2, line)
  stroke('M250 208 Q320 219 380 208 Q428 198 456 178', line, 2.5)
  // Rubber covers the toe and thins out under the forefoot; the heel keeps one strip.
  panel(
    'M470 130 Q488 141 485 162 Q481 190 446 212 Q398 240 318 239 L268 234 Q352 236 406 220 Q456 202 472 170 Q478 150 470 130 Z',
    trim,
    3.5,
    line,
  )
  panel(
    'M74 225 Q124 238 186 236 Q214 235 236 228 Q214 244 168 244 Q112 245 74 225 Z',
    trim,
    3.5,
    line,
  )
}

// The ground streams past each shoe at its own pace. Whole cycles per loop keep the seam invisible.
const cycles = 12

export function drawRacePace(
  ctx: Pen,
  c: WrappedPalette,
  phase: number,
  gain: number,
  dark: boolean,
) {
  const flats: [number, number, number, number, number, string, string][] = [
    [96, 106, 1.28, -0.19, cycles, c.swim, c.bike],
    [384, 280, 1.32, -0.11, Math.round(cycles * gain), c.run, c.accent],
  ]
  // Foam stays pale and its seams dark in both editions.
  const [line, foam] = dark ? [c.paper, c.ink] : [c.ink, c.paper]
  for (const [x, y, scale, tilt, speed, color, trim] of flats) {
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(tilt)
    ctx.scale(scale, scale)
    ctx.lineCap = 'butt'
    const gap = 150
    for (const [row, start] of [14, 62, 38, 74].entries()) {
      const h = 92 + row * 30
      const dash = 88 - (row % 2) * 34
      ctx.setLineDash([dash, gap - dash])
      ctx.lineDashOffset = -start - phase * speed * gap
      ctx.beginPath()
      ctx.moveTo(30, h)
      ctx.lineTo(-130, h)
      ctx.strokeStyle = row % 2 ? c.ink : trim
      ctx.lineWidth = row % 2 ? 4 : 7
      ctx.stroke()
    }
    ctx.setLineDash([])
    flat(ctx, c, foam, line, color, trim)
    ctx.restore()
  }
}
