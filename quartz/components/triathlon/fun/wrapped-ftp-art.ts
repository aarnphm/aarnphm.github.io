import type { FtpMark } from '../../../util/triathlon-wrapped-progress'
import { shortDate } from '../../../util/triathlon-card/metric-text'
import { annotate, pencil, stage, turn } from './wrapped-paint'
import { atlases } from './wrapped-plates'

type Pen = CanvasRenderingContext2D
const cloth = ['balloon-0', 'balloon-1', 'balloon-2', 'balloon-3', 'balloon-4'] as const

// One balloon per month, tethered by date and flying as high as that month's estimate.
// The highest one carries the bike.
export function drawFtp(ctx: Pen, marks: FtpMark[], phase: number, mono: string) {
  const put = stage(ctx, 'ftp', atlases.ftp)
  if (!put) return
  const highest = Math.max(...marks.map(m => m.estimate))
  const span = Math.max(32, highest - Math.min(...marks.map(m => m.estimate)))
  const month = (date: string) => Number(date.slice(5, 7))
  const start = month(marks[0].date)
  const width = marks.length < 3 ? 480 : 860
  const steps = (month(marks[marks.length - 1].date) - start + 12) % 12
  const scale = Math.max(0.5, Math.min(1, width / Math.max(1, steps) / 145))
  const best = marks.findIndex(m => m.estimate === highest)
  const balloons = marks.map((m, i) => {
    const x = steps ? 540 - width / 2 + (width * ((month(m.date) - start + 12) % 12)) / steps : 540
    const sway = phase * turn + i * 1.9
    return {
      x,
      flyX: x + 6 * Math.sin(sway),
      flyY: 166 + ((highest - m.estimate) * 190) / span + 4 * Math.cos(sway),
      tilt: 0.025 * Math.sin(sway - 0.6),
      peg: 498 + 9 * Math.sin(i * 2.3),
      label: shortDate(m.date).split(' ')[0].toLowerCase(),
      name: i === best ? ('balloon-best' as const) : cloth[i % cloth.length],
    }
  })

  const drift = 24 * Math.sin(phase * turn)
  // The note goes over the lower half of the year.
  const half = (from: number, to: number) => {
    const part = balloons.filter(({ x }) => x >= from && x <= to)
    return part.length ? Math.min(...part.map(b => b.flyY)) : 645
  }
  const left = half(0, 430) >= half(650, 1080)
  put('cloud-0', (left ? 330 : 750) + drift, 146)
  put('cloud-1', (left ? 610 : 470) - drift, 100)
  put('scene', 0, 290)

  ctx.lineCap = 'round'
  for (const { x, peg, flyX, flyY, name } of balloons) {
    const hang = flyY + (name === 'balloon-best' ? 194 : 136) * scale
    ctx.fillStyle = 'rgba(58, 84, 60, .28)'
    ctx.beginPath()
    ctx.ellipse(x + 26, peg + 2, 30 * scale, 7 * scale, 0, 0, turn)
    ctx.fill()
    ctx.strokeStyle = '#8a5a34'
    ctx.lineWidth = 2.5
    ctx.beginPath()
    ctx.moveTo(flyX, hang)
    ctx.quadraticCurveTo(x + 10, (hang + 2 * peg) / 3, x, peg - 6)
    ctx.stroke()
    ctx.lineWidth = 6
    ctx.beginPath()
    ctx.moveTo(x - 2, peg - 8)
    ctx.lineTo(x + 2, peg + 5)
    ctx.stroke()
  }
  for (const { flyX, flyY, tilt, name } of balloons)
    // Placed by the widest part of the cloth.
    put(name, flyX, flyY + (name === 'balloon-best' ? 49 : 40) * scale, { scale, angle: tilt })

  ctx.fillStyle = pencil
  ctx.textAlign = 'center'
  ctx.font = '28px ' + mono
  for (const { x, label } of balloons) ctx.fillText(label, x, 574)
  annotate(ctx, 'altitude in watts', mono, left ? 292 : 1032, 84)
}
