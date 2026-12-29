import type { WrappedPalette } from './wrapped-art'
import type { WrappedStory } from './wrapped-stories'

type Pen = CanvasRenderingContext2D
const turn = Math.PI * 2

// A split-seconds stopwatch. Both hands leave twelve together: one stops on the new best,
// the other runs on to the old one. The small register holds the minutes.
export function drawStopwatch(
  ctx: Pen,
  c: WrappedPalette,
  phase: number,
  { seconds, saved }: { seconds: number; saved: number | null },
  dark: boolean,
  font: string,
) {
  // The dial stays pale and its seams dark in both editions, like the shoes.
  const [line, face] = dark ? [c.paper, c.ink] : [c.ink, c.paper]
  const shape = (outline: string | Path2D, fill: string, weight = 5) => {
    const path = typeof outline === 'string' ? new Path2D(outline) : outline
    ctx.fillStyle = fill
    ctx.fill(path)
    ctx.lineWidth = weight
    ctx.strokeStyle = line
    ctx.stroke(path)
  }
  const disc = (y: number, r: number, fill: string, weight = 5) => {
    const path = new Path2D()
    path.arc(0, y, r, 0, turn)
    shape(path, fill, weight)
  }
  const tube = (path: Path2D, width: number, color: string) => {
    ctx.lineWidth = width
    ctx.strokeStyle = line
    ctx.stroke(path)
    ctx.lineWidth = width - 10
    ctx.strokeStyle = color
    ctx.stroke(path)
  }
  const ticks = (n: number, r: number, size: (i: number) => [width: number, length: number]) => {
    ctx.fillStyle = line
    for (let i = 0; i < n; i++) {
      const [width, length] = size(i)
      ctx.fillRect(-width / 2, -r, width, length)
      ctx.rotate(turn / n)
    }
  }
  ctx.lineJoin = 'round'
  ctx.lineCap = 'round'

  // The lanyard runs through the bow and off both sides of the print.
  const cord = new Path2D(
    'M-30 486 C130 470 190 350 268 226 C350 96 470 40 598 66 C720 88 770 176 868 190 C960 202 1010 130 1110 96',
  )
  tube(cord, 32, c.run)
  ctx.lineWidth = 3
  ctx.strokeStyle = line
  ctx.stroke(cord)

  ctx.translate(540, 383)
  ctx.rotate(0.2)
  tube(new Path2D('M-37 -262 C-78 -300 -52 -346 0 -346 C52 -346 78 -300 37 -262'), 20, c.bike)
  shape('M-17 -240 V-272 H17 V-240 Z', c.bike)
  shape('M-24 -304 V-315 Q-24 -321 -18 -321 H18 Q24 -321 24 -315 V-304 Z', c.accent)
  shape(
    'M-34 -298 Q-34 -304 -28 -304 H28 Q34 -304 34 -298 V-274 Q34 -268 28 -268 H-28 Q-34 -268 -34 -274 Z',
    face,
  )
  ctx.fillStyle = line
  for (let x = -24; x <= 24; x += 8) ctx.fillRect(x - 1.5, -298, 3, 24)
  // The split pusher sits on the shoulder.
  ctx.save()
  ctx.rotate(-0.7)
  shape('M-11 -238 V-262 H11 V-238 Z', c.bike)
  shape('M-22 -260 V-270 Q-22 -276 -16 -276 H16 Q22 -276 22 -270 V-260 Z', c.accent)
  ctx.restore()

  disc(0, 246, c.bike, 6)
  disc(0, 222, face, 5)

  const split = seconds % 60
  const gap = saved && saved < 60 ? saved : 0
  const angle = (s: number) => (turn * s) / 60
  if (gap) {
    ctx.strokeStyle = c.run
    ctx.lineWidth = 26
    ctx.lineCap = 'butt'
    ctx.beginPath()
    ctx.arc(0, 0, 197, angle(split) - Math.PI / 2, angle(split + gap) - Math.PI / 2)
    ctx.stroke()
  }
  ticks(120, 210, i => (i % 10 === 0 ? [7, 26] : i % 2 === 0 ? [3.5, 18] : [1.5, 10]))
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.font = `500 37px ${font}`
  for (let s = 5; s <= 60; s += 5)
    ctx.fillText(String(s), 157 * Math.sin(angle(s)), 3 - 157 * Math.cos(angle(s)))
  ctx.textBaseline = 'alphabetic'

  ctx.save()
  ctx.translate(0, 83)
  disc(0, 51, c.swim, 4)
  ticks(12, 45, i => (i % 3 === 0 ? [5, 13] : [2.5, 8]))
  ctx.rotate(angle(Math.floor(seconds / 60)))
  shape('M-4 10 L-1.5 -40 H1.5 L4 10 Z', line, 2)
  ctx.restore()

  // Rest on the result, fly back to twelve, then run the last minute again.
  const back = Math.min(1, Math.max(0, (phase - 0.4) / 0.05))
  const run = Math.max(0, (phase - 0.47) / 0.5) * (split + gap)
  const hand = (stop: number, color: string) => {
    const home = stop > 30 ? 60 : 0
    const at =
      phase < 0.47 ? stop + (home - stop) * back * back * (3 - 2 * back) : Math.min(stop, run)
    ctx.save()
    ctx.rotate(angle(at))
    shape('M-7 36 L-3 -203 H3 L7 36 Z', color, 3)
    disc(38, 11, color, 3)
    ctx.restore()
  }
  if (gap) hand(split + gap, line)
  hand(split, c.accent)
  disc(0, 15, line, 2)
  disc(0, 6, face, 1)
}

export function drawWeek(
  ctx: Pen,
  story: Extract<WrappedStory, { id: 'week' }>,
  c: WrappedPalette,
  mono: string,
) {
  const max = Math.max(...story.week.map(day => day.seconds))
  ctx.font = '38px ' + mono
  ctx.textAlign = 'center'
  for (const [i, day] of story.week.entries()) {
    const x = 126 + 138 * i
    let y = 530
    const height = (460 * day.seconds) / max
    ctx.fillStyle = c.ink
    ctx.fillText(day.name.slice(0, 3), x, 605)
    ctx.fillRect(x - 55, 541, 110, 3)
    for (const sport of ['swim', 'bike', 'run'] satisfies ('swim' | 'bike' | 'run')[]) {
      const h = (460 * day[sport]) / max
      y -= h
      ctx.fillStyle = c[sport]
      ctx.fillRect(x - 52, y, 104, h)
    }
    ctx.fillStyle = c.paper
    for (let j = 1; j < 6; j++) ctx.fillRect(x - 53.5 + 17.3 * j, 530 - height, 3, height)
    if (day.seconds === max) {
      ctx.beginPath()
      ctx.moveTo(x - 13, 27)
      ctx.lineTo(x + 13, 27)
      ctx.lineTo(x, 48)
      ctx.fillStyle = c.ink
      ctx.fill()
    }
  }
}
