import { atlases, type Frame } from './wrapped-plates'

type Pen = CanvasRenderingContext2D
export const turn = 2 * Math.PI

/** Every painting sits on white paper, so what is written on it stays dark in both editions. */
export const pencil = '#4b443c'

const prints = new Map<string, ImageBitmap>()
const loading = new Map<string, Promise<void>>()

export const printOf = (file: string) => prints.get(file)

async function develop(file: string) {
  const response = await fetch(`/static/triathlon/${file}.webp`)
  if (response.ok) prints.set(file, await createImageBitmap(await response.blob()))
}

/** Resolves once every file is decoded; undefined when there is nothing to wait for. */
export function loadPaint(files: string[]): Promise<unknown> | undefined {
  const missing = files.filter(file => !prints.has(file))
  if (!missing.length) return
  return Promise.all(
    missing.map(file => {
      const pending =
        loading.get(file) ??
        develop(file)
          .catch(() => {})
          .finally(() => loading.delete(file))
      loading.set(file, pending)
      return pending
    }),
  )
}

export type Painting = keyof typeof atlases
export const isPainting = (id: string): id is Painting => Object.hasOwn(atlases, id)
export const paintingFiles = (id: string) => [
  'wrapped/sheet',
  'wrapped/' + id,
  // These two share the figures that do laps.
  ...(id === 'run' || id === 'prs' ? ['wrapped/jog'] : []),
]

export interface Pose {
  scale?: number
  /** Overrides `scale` along one axis. */
  sx?: number
  sy?: number
  angle?: number
  alpha?: number
}

/** Draws one piece of an atlas with its own origin at x, y. */
export type Put<Name extends string> = (name: Name, x: number, y: number, pose?: Pose) => void

/** Places pieces of one atlas; undefined until it has arrived. */
export function brush<Name extends string>(
  ctx: Pen,
  id: string,
  frames: Record<Name, Frame>,
): Put<Name> | undefined {
  const atlas = prints.get('wrapped/' + id)
  if (!atlas) return
  return (name, x, y, { scale = 1, sx = scale, sy = scale, angle = 0, alpha = 1 } = {}) => {
    const [left, top, w, h, ox, oy] = frames[name]
    ctx.save()
    ctx.translate(x, y)
    if (angle) ctx.rotate(angle)
    ctx.scale(sx, sy)
    ctx.globalAlpha *= alpha
    ctx.drawImage(atlas, left, top, w, h, ox, oy, w, h)
    ctx.restore()
  }
}

/** Posters that are one whole sheet of paper, so their pictures need no strip of it. */
export const onPaper = new WeakSet<Pen>()

/** Lays the torn paper, then hands back the brush for the atlas that goes on it. */
export function stage<Name extends string>(ctx: Pen, id: string, frames: Record<Name, Frame>) {
  const paper = prints.get('wrapped/sheet')
  if (paper && !onPaper.has(ctx)) ctx.drawImage(paper, 0, 0)
  return paper && brush(ctx, id, frames)
}

/** Printing colours for the sheet, which is white in both editions. */
export const inks = { paper: '#fbfaf6', ink: '#1c1c1f' }

let plate: CanvasRenderingContext2D | null | undefined

/** Prints flat artwork on the torn paper: it picks up the grain and stops at the torn edge. */
export function press(ctx: Pen, draw: (ctx: Pen) => void) {
  const paper = prints.get('wrapped/sheet')
  if (!paper) return
  if (plate === undefined) {
    const canvas = document.createElement('canvas')
    canvas.width = 1080
    canvas.height = 645
    plate = canvas.getContext('2d')
  }
  if (!plate) return
  plate.clearRect(0, 0, 1080, 645)
  draw(plate)
  if (onPaper.has(ctx)) {
    // The strip still gives the picture its ragged top and bottom, and the card its sides.
    const card = prints.get('wrapped/paper/card')
    plate.save()
    plate.globalCompositeOperation = 'destination-in'
    plate.drawImage(paper, 0, 0)
    if (card) plate.drawImage(card, 0, 362, 1080, 645, 0, 0, 1080, 645)
    plate.restore()
    ctx.save()
    ctx.globalCompositeOperation = 'multiply'
    ctx.drawImage(plate.canvas, 0, 0)
    ctx.restore()
    return
  }
  plate.save()
  plate.globalCompositeOperation = 'multiply'
  plate.drawImage(paper, 0, 0)
  plate.globalCompositeOperation = 'destination-in'
  plate.drawImage(paper, 0, 0)
  plate.restore()
  ctx.drawImage(plate.canvas, 0, 0)
}

/** One quiet line of type that says what is being counted. */
export function annotate(ctx: Pen, text: string, mono: string, x = 1032, y = 584) {
  ctx.save()
  ctx.font = '23px ' + mono
  ctx.textAlign = 'right'
  ctx.fillStyle = pencil
  // A torn sheet needs wider margins than a printed one.
  if (onPaper.has(ctx)) x = Math.min(1020, Math.max(x, 56 + ctx.measureText(text).width))
  ctx.fillText(text, x, y)
  ctx.restore()
}

/** The same scatter on every frame and every visit. */
export function dice(seed: number) {
  let state = seed
  return () => {
    state = (state * 16807) % 2147483647
    return state / 2147483647
  }
}

/** A smooth line through the points, walked by its length in canvas pixels. */
export function trail(spots: readonly (readonly [number, number])[], closed = false) {
  const samples: { x: number; y: number; at: number }[] = []
  const n = spots.length
  const spot = (i: number) => (closed ? spots[(i + n) % n] : spots[Math.max(0, Math.min(n - 1, i))])
  let at = 0
  for (let i = 0; i < (closed ? n : n - 1); i++)
    for (let step = 0; step < 12; step++) {
      const t = step / 12
      const curve = (axis: 0 | 1) => {
        const [a, b, c, d] = [
          spot(i - 1)[axis],
          spot(i)[axis],
          spot(i + 1)[axis],
          spot(i + 2)[axis],
        ]
        return (
          0.5 *
          (2 * b +
            (c - a) * t +
            (2 * a - 5 * b + 4 * c - d) * t * t +
            (3 * b - a - 3 * c + d) * t ** 3)
        )
      }
      const next = { x: curve(0), y: curve(1) }
      const last = samples.at(-1)
      if (last) at += Math.hypot(next.x - last.x, next.y - last.y)
      samples.push({ ...next, at })
    }
  const [x, y] = spot(closed ? 0 : n - 1)
  const last = samples[samples.length - 1]
  at += Math.hypot(x - last.x, y - last.y)
  samples.push({ x, y, at })
  return {
    length: at,
    /** Position and heading at a distance from the start. */
    walk(distance: number) {
      const s = Math.max(0, Math.min(at, distance))
      let low = 0
      let high = samples.length - 1
      while (high - low > 1) {
        const middle = (low + high) >> 1
        if (samples[middle].at <= s) low = middle
        else high = middle
      }
      const a = samples[low]
      const b = samples[high]
      const t = b.at > a.at ? (s - a.at) / (b.at - a.at) : 0
      return {
        x: a.x + (b.x - a.x) * t,
        y: a.y + (b.y - a.y) * t,
        angle: Math.atan2(b.y - a.y, b.x - a.x),
      }
    },
  }
}
