import type { FtpMark } from '../../../util/triathlon-wrapped-progress'
import type { WrappedPalette } from './wrapped-art'
import { shortDate } from '../../../util/triathlon-card/metric-text'
import { matchedSmoothPath } from '../analytics/panels/matched/shared'

const base = 540
const strata = 11

// The ridgeline is the actual month-by-month estimate. A summit flag marks its maximum.
export function drawFtp(
  ctx: CanvasRenderingContext2D,
  { paper, ink, bike, swim, accent }: WrappedPalette,
  phase: number,
  marks: FtpMark[],
  mono: string,
) {
  const highest = Math.max(...marks.map(m => m.estimate))
  const span = Math.max(32, highest - Math.min(...marks.map(m => m.estimate)))
  const month = (date: string) => Number(date.slice(5, 7))
  const start = month(marks[0].date)
  const width = marks.length < 3 ? 580 : 850
  const steps = (month(marks[marks.length - 1].date) - start + 12) % 12
  const points = marks.map(m => ({
    x: steps ? 540 - width / 2 + (width * ((month(m.date) - start + 12) % 12)) / steps : 540,
    y: 172 + ((highest - m.estimate) * 220) / span,
    label: shortDate(m.date).split(' ')[0].toLowerCase(),
  }))
  const summit = points[marks.findIndex(m => m.estimate === highest)]
  const left = points[0]
  const right = points[points.length - 1]

  // Each layer keeps the ridge's shape and flattens toward the base, so none of them cross.
  const layer = (depth: number) => {
    const y = (value: number) => base - (base - value) * (1 - depth)
    const ridge = matchedSmoothPath(
      points.map(p => p.y),
      i => points[i].x,
      y,
    )
    // Each estimate covers its month, so the ends run flat to the edge of the block.
    return new Path2D(`M56 ${y(left.y)}${ridge.replace('M', 'L')}L1024 ${y(right.y)}`)
  }
  const ridge = layer(0)
  ctx.lineJoin = 'round'
  ctx.lineCap = 'butt'
  const body = new Path2D(ridge)
  body.lineTo(1024, base)
  body.lineTo(56, base)
  ctx.fillStyle = bike
  ctx.fill(body)
  for (let i = 1; i < strata; i++) {
    const band = i % 3 === 0
    ctx.strokeStyle = band ? swim : paper
    ctx.lineWidth = band ? 9 : 4
    ctx.stroke(layer(i / strata))
  }
  ctx.strokeStyle = ink
  ctx.lineWidth = 8
  ctx.stroke(ridge)

  ctx.lineWidth = 6
  ctx.beginPath()
  ctx.moveTo(summit.x, summit.y)
  ctx.lineTo(summit.x, summit.y - 139)
  ctx.stroke()
  // The cloth is pinned at the pole; the ripple grows toward the fly end.
  ctx.save()
  ctx.translate(summit.x, summit.y - 136)
  ctx.scale(summit.x > 850 ? -1 : 1, 1)
  const ripple = (x: number) => 11 * (x / 124) * Math.sin(x / 21 - phase * 4 * Math.PI)
  ctx.beginPath()
  for (let x = 0; x <= 124; x += 4) ctx.lineTo(x, ripple(x))
  ctx.lineTo(104, 33 + ripple(104))
  for (let x = 124; x >= 0; x -= 4) ctx.lineTo(x, 66 + ripple(x))
  ctx.closePath()
  ctx.fillStyle = accent
  ctx.fill()
  ctx.restore()

  ctx.font = '34px ' + mono
  ctx.textAlign = 'center'
  for (const { x, y, label } of points) {
    ctx.beginPath()
    ctx.arc(x, y, 13, 0, 2 * Math.PI)
    ctx.fillStyle = paper
    ctx.fill()
    ctx.strokeStyle = ink
    ctx.lineWidth = 7
    ctx.stroke()
    ctx.fillStyle = ink
    ctx.fillText(label, x, 602)
  }
}
