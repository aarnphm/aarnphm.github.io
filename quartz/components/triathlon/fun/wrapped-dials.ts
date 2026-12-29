import type { WrappedPalette } from './wrapped-art'
import type { WrappedStory } from './wrapped-stories'

type Pen = CanvasRenderingContext2D
const turn = Math.PI * 2

export function drawStopwatch(
  ctx: Pen,
  c: WrappedPalette,
  phase: number,
  seconds: number,
  saved: number | null,
) {
  const { ink, paper, run, bike, swim } = c
  const circle = (x: number, y: number, r: number, color: string) => {
    ctx.beginPath()
    ctx.arc(x, y, r, 0, turn)
    ctx.fillStyle = color
    ctx.fill()
  }
  const rect = (x: number, y: number, w: number, h: number, color: string) => {
    ctx.fillStyle = color
    ctx.fillRect(x, y, w, h)
  }
  // A woven finish tape. Neighbouring squares share corners along the wave.
  ctx.save()
  ctx.translate(540, 324)
  ctx.rotate(-0.21)
  const edge = (x: number, row: number) => row * 44 + 42 * Math.sin(x / 112) + 11 * Math.cos(x / 62)
  for (let i = -14; i < 14; i++) {
    for (let j = -2; j < 2; j++) {
      const x = i * 44
      ctx.fillStyle = (i + j) % 2 ? ink : run
      ctx.beginPath()
      ctx.moveTo(x, edge(x, j))
      ctx.lineTo(x + 44, edge(x + 44, j))
      ctx.lineTo(x + 44, edge(x + 44, j + 1))
      ctx.lineTo(x, edge(x, j + 1))
      ctx.closePath()
      ctx.fill()
    }
  }
  ctx.restore()
  ctx.translate(540, 355)
  ctx.rotate(0.21)
  circle(0, -265, 57, ink)
  circle(0, -265, 44, paper)
  rect(-19, -277, 38, 76, ink)
  rect(-43, -293, 86, 36, ink)
  for (let x = -36; x <= 36; x += 9) rect(x, -288, 4, 25, paper)
  for (const side of [-1, 1]) {
    ctx.save()
    ctx.rotate(0.68 * side)
    rect(-18, -266, 36, 60, ink)
    rect(-36, -279, 72, 31, ink)
    rect(-29, -273, 58, 17, side < 0 ? bike : run)
    ctx.restore()
  }
  circle(0, 13, 259, ink)
  circle(0, 8, 254, paper)
  circle(0, 0, 254, ink)
  circle(0, 0, 246, bike)
  circle(0, 0, 235, ink)
  circle(0, 0, 226, paper)
  // Seconds saved, shaded on the scale from the new split to the old best.
  const split = turn * (seconds / 60)
  if (saved && saved < 60) {
    ctx.strokeStyle = run
    ctx.lineWidth = 48
    ctx.beginPath()
    ctx.arc(0, 0, 197, split - Math.PI / 2, split + turn * (saved / 60) - Math.PI / 2)
    ctx.stroke()
  }
  for (let i = 0; i < 60; i++) {
    ctx.save()
    ctx.rotate((turn * i) / 60)
    const major = i % 5 === 0
    const w = major ? 10 : 4
    rect(-w / 2, -211, w, major ? 34 : 16, ink)
    ctx.restore()
  }
  const hand = (angle: number, length: number, width: number, color: string) => {
    ctx.save()
    ctx.rotate(angle)
    ctx.fillStyle = color
    ctx.beginPath()
    ctx.moveTo(-width, length / 5)
    ctx.lineTo(0, -length)
    ctx.lineTo(width, length / 5)
    ctx.closePath()
    ctx.fill()
    ctx.restore()
  }
  ctx.save()
  ctx.translate(0, -97)
  circle(0, 0, 58, ink)
  circle(0, 0, 53, swim)
  for (let i = 0; i < 12; i++) {
    ctx.rotate(turn / 12)
    rect(-2, -47, 4, 10, paper)
  }
  hand((seconds / 3600) * turn, 40, 5, ink)
  circle(0, 0, 8, paper)
  ctx.restore()
  // The hand rests on the split, then runs one minute back round to it.
  const sweep = Math.max(0, (phase - 0.4) / 0.6)
  const angle = split + turn * sweep * sweep * (3 - 2 * sweep)
  hand(angle, 207, 12, ink)
  hand(angle, 199, 7, c.accent)
  circle(0, 0, 19, ink)
  circle(0, 0, 10, run)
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
