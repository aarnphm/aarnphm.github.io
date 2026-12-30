import type { WrappedStory } from './wrapped-stories'
import { printOf } from './wrapped-paint'
import { letters } from './wrapped-paper-plates'

type Pen = CanvasRenderingContext2D
type Paint = readonly [top: string, bottom: string]

export const paperFiles = ['paper/card', 'paper/shadow', 'paper/letters'].map(f => 'wrapped/' + f)

const em = 128
export const lead: Paint = ['#5f554b', '#403931']
export const markers: Paint[] = [
  ['#2bb3a8', '#1d8f97'],
  ['#b4cc3c', '#8fae2a'],
  ['#ff8d76', '#f0644f'],
]

/** The tube each headline is painted from. */
export const paints: Record<WrappedStory['id'], Paint> = {
  year: ['#f08a24', '#d8442c'],
  swim: ['#27a7c4', '#1668b4'],
  bike: ['#f0503a', '#b8242c'],
  run: ['#fa6a4c', '#d8324a'],
  prs: ['#3a94d6', '#4a52c0'],
  power: ['#f0503a', '#b8242c'],
  ftp: ['#ee7f2a', '#cf3f30'],
  pace: ['#5f74d8', '#3c4fae'],
  places: ['#1fa38f', '#1c7690'],
  park: ['#ee6fa0', '#c23f7c'],
  mix: ['#22a99b', '#2f7fc0'],
  streak: ['#ea9a18', '#d06a1c'],
  peak: ['#4a6bd0', '#2f3f96'],
  week: ['#e0573f', '#98406a'],
  words: ['#8a5cc0', '#5a3f9c'],
  topics: ['#2f9d6a', '#1d6f62'],
  notes: ['#6fae2c', '#2f7f3a'],
  burst: ['#e0573f', '#a83258'],
}

/** Covers part of the poster with the sheet. Nothing drawn later lands past the torn edge. */
export function lay(ctx: Pen, y: number, height: number) {
  const card = printOf('wrapped/paper/card')
  ctx.clearRect(0, 0, 1080, height)
  if (card) ctx.drawImage(card, 0, y, 1080, height, 0, 0, 1080, height)
  else {
    ctx.fillStyle = '#fbfaf6'
    ctx.fillRect(14, y ? 0 : 14, 1052, y ? height : height - 28)
  }
  ctx.globalCompositeOperation = 'source-atop'
}

/** Goes in last, under the sheet. A film has no transparency, so it also needs a desk. */
export function ground(ctx: Pen, y: number, height: number, desk?: string) {
  ctx.globalCompositeOperation = 'destination-over'
  const shadow = printOf('wrapped/paper/shadow')
  if (shadow) ctx.drawImage(shadow, 0, y / 4, 270, height / 4, 0, 0, 1080, height)
  if (desk) {
    ctx.fillStyle = desk
    ctx.fillRect(0, 0, 1080, height)
  }
  ctx.globalCompositeOperation = 'source-over'
}

const pads: Pen[] = []
function pad(slot: 0 | 1) {
  const known = pads[slot]
  if (known) {
    known.clearRect(0, 0, 1080, 220)
    return known
  }
  const canvas = document.createElement('canvas')
  canvas.width = 1080
  canvas.height = 220
  const made = canvas.getContext('2d')
  if (made) pads[slot] = made
  return made
}

// The atlas is painted in one neutral colour. Multiplying by a wash keeps its ridges.
function tint(ctx: Pen, y: number, height: number, [top, bottom]: Paint, draw: (ctx: Pen) => void) {
  const shapes = pad(0)
  const wash = pad(1)
  if (!shapes || !wash) return
  shapes.save()
  draw(shapes)
  shapes.restore()
  const color = wash.createLinearGradient(0, 160 - height, 0, 160)
  color.addColorStop(0, top)
  color.addColorStop(1, bottom)
  wash.save()
  wash.fillStyle = color
  wash.fillRect(0, 0, 1080, 220)
  wash.globalCompositeOperation = 'multiply'
  wash.drawImage(shapes.canvas, 0, 0)
  wash.globalCompositeOperation = 'destination-in'
  wash.drawImage(shapes.canvas, 0, 0)
  wash.restore()
  ctx.drawImage(wash.canvas, 0, y - 160)
}

/** Paints a line in the pen's current font, spaced and kerned as the font itself would set it. */
export function letter(ctx: Pen, text: string, x: number, y: number, size: number, paint: Paint) {
  const atlas = printOf('wrapped/paper/letters')
  if (!atlas) {
    ctx.fillStyle = paint[1]
    ctx.fillText(text, x, y)
    return
  }
  const scale = size / em
  const { font, letterSpacing } = ctx
  tint(ctx, y, size * 0.72, paint, pen => {
    pen.font = font
    pen.letterSpacing = letterSpacing
    pen.imageSmoothingQuality = 'high'
    pen.fillStyle = '#dcdcdc'
    let set = ''
    for (const key of text) {
      set += key
      const at = x + pen.measureText(set).width - pen.measureText(key).width
      const frame = Object.hasOwn(letters, key) ? letters[key] : undefined
      if (!frame) {
        pen.fillText(key, at, 160)
        continue
      }
      const [left, top, w, h, ox, oy] = frame
      const [dx, dy] = [at + ox * scale, 160 + oy * scale]
      pen.drawImage(atlas, left, top, w, h, dx, dy, w * scale, h * scale)
    }
  })
}

/** One pull of the brush, its middle at y. */
export function streak(
  ctx: Pen,
  i: 0 | 1 | 2,
  x: number,
  y: number,
  w: number,
  h: number,
  paint: Paint,
) {
  const atlas = printOf('wrapped/paper/letters')
  if (!atlas) {
    ctx.fillStyle = paint[0]
    ctx.fillRect(x, y - h / 4, w, h / 2)
    return
  }
  const [left, top, sw, sh] = letters[`bar-${i}`]
  tint(ctx, y + h, h * 2, paint, pen =>
    pen.drawImage(atlas, left, top, sw, sh, x, 160 - h * 1.5, w, h),
  )
}
