import type { WrappedPlace } from '../../../util/triathlon-wrapped-places'
import type { WrappedPalette } from './wrapped-art'
import { plateHeight, plateWidth, relight, type Lamp, type ReliefCard } from './wrapped-relief'
import { stamp } from './wrapped-stories'

type Pen = CanvasRenderingContext2D
const turn = 2 * Math.PI

// One painted card per place, keyed by the reverse geocode of the session's start.
const art = new Map([
  ['Toronto', 'toronto'],
  ['Halton Region', 'halton-hills'],
  ['Halton Hills', 'halton-hills'],
  ['Bridgetown', 'bridgetown'],
])
const prints = new Map<string, ImageBitmap>()
const loading = new Map<string, Promise<void>>()
const width = 312
const height = 416
const edge = 14
const foot = 42

// The brushwork is an SVG of some thirty thousand strokes, kept in place-sources/ and baked
// ahead of time at twice the size it prints. The bitmap decodes off the main thread.
async function develop(file: string) {
  const response = await fetch(`/static/triathlon/places/${file}.webp`)
  if (response.ok) prints.set(file, await createImageBitmap(await response.blob()))
}

const cards = (places: WrappedPlace[]) =>
  places.slice(0, 3).flatMap(({ name }) => art.get(name) ?? [])

/** Resolves once every card in this print is ready; undefined when there is nothing to wait for. */
export function loadPostage(places: WrappedPlace[]): Promise<unknown> | undefined {
  const missing = cards(places).filter(file => !prints.has(file))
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

// Places without a card yet get the hills print.
function hills(ctx: Pen, c: WrappedPalette, phase: number) {
  const { paper, ink, swim, bike, run } = c
  const fill = (d: string, color: string) => {
    ctx.fillStyle = color
    ctx.fill(new Path2D(d))
  }
  const angle = phase * turn
  ctx.fillStyle = bike
  ctx.fillRect(0, 0, 280, 340)
  ctx.beginPath()
  ctx.arc(185, 92, 50, 0, turn)
  ctx.fillStyle = run
  ctx.fill()
  fill('M0 175 Q55 88 158 158 T300 131 L300 340 H0Z', swim)
  fill('M0 205 Q98 182 160 150 T300 164 V340 H0Z', ink)
  fill('M0 212 Q96 198 155 158 Q189 142 257 139 Q209 140 157 165 Q99 197 0 220Z', paper)
  for (let i = 0; i < 8; i++) {
    ctx.save()
    ctx.translate(19 + i * 34, 274 - 12 * Math.cos(i))
    const size = 0.6 + ((i * 7) % 5) / 6
    ctx.scale(size, size)
    fill(
      'M0 -103 L-16 -70 H-9 L-25 -45 H-16 L-30 -20 H-3 V0 H3 V-20 H30 L16 -45 H25 L9 -70 H16Z',
      i % 3 ? ink : paper,
    )
    ctx.restore()
  }
  ctx.fillStyle = ink
  ctx.fillRect(0, 241, 280, 99)
  for (let row = 0; row < 8; row++) {
    ctx.beginPath()
    const y = 243 + row * 14
    for (let x = -5; x <= 286; x += 4) {
      const wave = 4 * Math.sin(x / 19 - angle + row * 0.42)
      ctx.lineTo(x, y + wave)
    }
    ctx.lineWidth = row % 2 === 0 ? 5 : 2
    ctx.strokeStyle = row % 3 === 0 ? paper : bike
    ctx.stroke()
  }
}

// Perforations land on the corners, so the pitch divides each side evenly.
function perforate(ctx: Pen, w: number, h: number) {
  const across = Math.round(w / 20)
  const down = Math.round(h / 20)
  const hole = (x: number, y: number) => {
    ctx.moveTo(x + 6, y)
    ctx.arc(x, y, 6, 0, turn)
  }
  ctx.beginPath()
  for (let i = 0; i <= across; i++) for (const y of [0, h]) hole((i * w) / across, y)
  for (let i = 1; i < down; i++) for (const x of [0, w]) hole(x, (i * h) / down)
  ctx.fill()
}

export function drawPostage(
  ctx: Pen,
  places: WrappedPlace[],
  colors: WrappedPalette,
  phase: number,
  mono: string,
  lamp?: Lamp,
) {
  const shown = places.slice(0, 3)
  const scale = shown.length === 3 ? 1 : 1.24
  const w = width + 2 * edge
  const h = height + edge + foot
  const top = 322 - (h * scale) / 2
  if (lamp) lamp.glow += ((lamp.over ? 1 : 0) - lamp.glow) * 0.14
  const slots = new Map<ImageBitmap, number>()
  const painted: ReliefCard[] = []
  for (const [i, { name }] of shown.entries()) {
    const file = art.get(name)
    const bitmap = file && prints.get(file)
    if (!bitmap) continue
    const left = 540 + (i - (shown.length - 1) / 2) * 348 * scale - (width * scale) / 2
    slots.set(bitmap, painted.length)
    painted.push({
      bitmap,
      lamp: lamp
        ? [(lamp.x - left) / (width * scale), (lamp.y - top - edge * scale) / (width * scale)]
        : [0, 0],
    })
  }
  const lit = relight(painted, phase, lamp?.glow ?? 0)
  for (const [i, place] of shown.entries()) {
    const side = i - (shown.length - 1) / 2
    // Hung by the top edge, each card stirs on its own beat and closes the loop.
    const sway = Math.sin(phase * turn + i * 2.1)
    ctx.save()
    ctx.translate(540 + side * 348 * scale, top + Math.abs(side) * 14)
    ctx.rotate(side * 0.035 + sway * 0.007)
    ctx.scale(scale, scale)
    ctx.translate(-w / 2, 0)
    ctx.fillStyle = colors.ink
    ctx.fillRect(0, 0, w, h)
    ctx.fillStyle = colors.paper
    perforate(ctx, w, h)
    ctx.save()
    ctx.beginPath()
    ctx.rect(edge, edge, width, height)
    ctx.clip()
    const file = art.get(place.name)
    const print = file && prints.get(file)
    if (print) {
      ctx.imageSmoothingQuality = 'high'
      ctx.drawImage(print, edge, edge, width, height)
      if (lit) {
        const x = (slots.get(print) ?? 0) * plateWidth
        const y = edge + height / 2
        ctx.drawImage(lit, x, 0, plateWidth, plateHeight, edge, y, width, height / 2)
      }
    } else if (file) {
      ctx.fillRect(edge, edge, width, height)
    } else {
      const cover = height / 340
      ctx.translate(w / 2 - 140 * cover, edge)
      ctx.scale(cover, cover)
      hills(ctx, colors, phase)
    }
    ctx.restore()
    ctx.fillStyle = colors.paper
    ctx.font = '29px ' + mono
    ctx.textAlign = 'center'
    ctx.fillText(stamp(place.first).toUpperCase(), w / 2, edge + height + 31)
    ctx.restore()
  }
}
