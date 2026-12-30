import type { WrappedWriting } from '../../../util/vault-writing'
import { annotate, dice, pencil, stage, turn } from './wrapped-paint'
import { writingPlates } from './wrapped-writing-plates'

type Pen = CanvasRenderingContext2D
export type WritingScene = keyof typeof writingPlates
export const isWriting = (id: string): id is WritingScene => Object.hasOwn(writingPlates, id)

const clamp = (n: number, low: number, high: number) => Math.max(low, Math.min(high, n))
const number = (n: number) => n.toLocaleString('en-US')

/** Type on a painted face. The models are seen slightly from the right, so level lines slope. */
function letter(ctx: Pen, text: string, x: number, y: number, slope: number, width: number) {
  ctx.save()
  ctx.transform(1, slope, 0, 1, x, y)
  ctx.fillText(text, 0, 0, width)
  ctx.restore()
}

const reamWords = 20_000
const tomes = [
  { name: 'tome-0', upTo: 15_000, height: 24, size: 18 },
  { name: 'tome-1', upTo: 60_000, height: 49, size: 25 },
  { name: 'tome-2', upTo: 170_000, height: 94, size: 29 },
  { name: 'tome-3', upTo: Infinity, height: 171, size: 32 },
] as const

// The year's pages on the left, the book on the right. The heavier pan hangs lower.
function drawScale(
  ctx: Pen,
  { words, book }: WrappedWriting,
  phase: number,
  mono: string,
  serif: string,
) {
  const put = stage(ctx, 'words', writingPlates.words)
  if (!put) return
  put('scene', 0, 85)
  const angle =
    clamp(1.2 * Math.log(book.words / words), -0.1, 0.1) + 0.009 * Math.sin(phase * turn)
  const pivot = { x: 541, y: 147 }
  put('beam', pivot.x, pivot.y, { angle })
  const hang = (side: number) => {
    const x = pivot.x + side * 307 * Math.cos(angle)
    const y = pivot.y + 6 + side * 307 * Math.sin(angle)
    put('pan', x, y + 133)
    return { x, floor: y + 231 }
  }
  const pages = hang(-1)
  const random = dice(11)
  for (let i = 0; i < Math.max(1, Math.round(words / reamWords)); i++) {
    const ream = (['ream-0', 'ream-1', 'ream-2'] as const)[Math.floor(random() * 3)]
    put(ream, pages.x + 8 * random() - 4, pages.floor - 6 - i * 11.6)
  }
  const shelf = hang(1)
  const { name, height, size } = tomes.find(tome => book.words < tome.upTo) ?? tomes[3]
  put(name, shelf.x, shelf.floor - height / 2)
  ctx.fillStyle = '#fff6dc'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.font = `500 ${size}px ${serif}`
  letter(ctx, book.title, shelf.x - 4, shelf.floor - height / 2 + 17, 0.013, 142)
  ctx.textBaseline = 'alphabetic'
  annotate(ctx, `a bundle for every ${number(reamWords)} words`, mono, 1032, 84)
}

// Biggest three along the bottom, where an open drawer hides nothing.
const fronts = [
  [274, 370],
  [540, 388],
  [805, 407],
  [274, 265],
  [540, 283],
  [805, 301],
] as const
const labels = [
  [-4, -1],
  [-9, 16],
  [-13, 34],
  [-18, 52],
] as const

function drawCabinet(
  ctx: Pen,
  { topics }: WrappedWriting,
  phase: number,
  mono: string,
  serif: string,
) {
  const put = stage(ctx, 'topics', writingPlates.topics)
  if (!put) return
  put('scene', 0, 14)
  for (const [slot, [x, y]] of fronts.entries()) {
    const topic = topics[slot]
    const share = topic ? topic.words / topics[0].words : 0
    const pull = (share > 0.75 ? 3 : share > 0.45 ? 2 : share > 0.2 ? 1 : 0) as 0 | 1 | 2 | 3
    const paint = ((slot + (slot > 2 ? 1 : 0)) % 3) as 0 | 1 | 2
    if (slot === 0) put('card', x + 40, y - 22 - 42 * Math.sin(phase * Math.PI) ** 2)
    put(`drawer-${paint}-${pull}`, x, y)
    if (!topic) continue
    ctx.fillStyle = pencil
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.font = '500 27px ' + serif
    const [dx, dy] = labels[pull]
    letter(ctx, topic.name, x + dx, y + dy, 0.068, 178)
    ctx.textBaseline = 'alphabetic'
  }
  annotate(ctx, 'more words, wider open', mono, 1032, 84)
}

const plants = ['pot-0', 'pot-1', 'pot-2', 'pot-3', 'pot-4', 'pot-5', 'pot-6'] as const
// Left and right ends of the four shelves, back to front. The watering can hides the rest of the last.
const shelves = [
  [111, 202, 987, 224],
  [106, 281, 983, 303],
  [102, 360, 978, 382],
  [97, 439, 812, 457],
] as const

function drawBench(ctx: Pen, { started }: WrappedWriting, phase: number, mono: string) {
  const put = stage(ctx, 'notes', writingPlates.notes)
  if (!put) return
  put('scene', 0, 40)
  const random = dice(29)
  const room = shelves.reduce((sum, [x0, , x1]) => sum + x1 - x0, 0)
  const scale = Math.min(0.62, room / (84 * Math.max(1, started)))
  let [used, potted] = [0, 0]
  for (const [row, [x0, y0, x1, y1]] of shelves.entries()) {
    used += x1 - x0
    const pots = Math.round((started * used) / room) - potted
    potted += pots
    for (let i = 0; i < pots; i++) {
      const at = (i + 0.5 + (random() - 0.5) * (pots < 10 ? 0.6 : 0.12)) / pots
      const size = scale * (0.92 + 0.14 * random())
      const angle = 0.025 * Math.sin(phase * turn + i * 0.7 + row)
      const plant = plants[Math.floor(random() * plants.length)]
      const base = 87 * size
      const x = x0 + (x1 - x0) * at + angle * base
      put(plant, x, y0 + (y1 - y0) * at - base, { scale: size, angle })
    }
  }
  put('can', 912, 476, { scale: 0.92, angle: 0.05 * Math.sin(phase * turn) })
  annotate(
    ctx,
    started ? `${number(started)} pots, one per new note` : 'nothing new potted',
    mono,
    1032,
    84,
  )
}

const weekdays = ['sun', 'mon', 'tue', 'wed', 'thu', 'fri', 'sat']

function drawTypewriter(ctx: Pen, { week }: WrappedWriting, phase: number, mono: string) {
  const put = stage(ctx, 'burst', writingPlates.burst)
  if (!put) return
  put('scene', 0, 72)
  // The carriage steps left a key at a time, then runs back for the next line.
  const typed = phase < 0.92 ? Math.floor(phase * 26) / 24 : (1 - phase) / 0.08
  const x = 540 + 16 - 32 * typed
  put('carriage', x, 160)
  const most = Math.max(...week.days)
  const first = new Date(week.start).getUTCDay()
  ctx.font = '21px ' + mono
  for (const [i, words] of week.days.entries()) {
    const y = 88 + i * 24.5
    ctx.fillStyle = pencil
    ctx.textAlign = 'left'
    letter(ctx, weekdays[(first + i) % 7], x - 152, y, 0.022, 46)
    ctx.textAlign = 'right'
    letter(ctx, words ? number(words) : '–', x + 158, y + 7, 0.022, 84)
    ctx.fillStyle = words === most ? '#e0573f' : '#5a86c4'
    ctx.save()
    ctx.transform(1, 0.022, 0, 1, x - 100, y - 15)
    ctx.fillRect(0, 0, (168 * words) / most, 15)
    ctx.restore()
  }
  put('machine', 540, 367)
  annotate(ctx, 'words a day', mono, 1032, 84)
}

export function drawWriting(
  ctx: Pen,
  scene: WritingScene,
  writing: WrappedWriting,
  phase: number,
  mono: string,
  serif: string,
) {
  if (scene === 'words') drawScale(ctx, writing, phase, mono, serif)
  else if (scene === 'topics') drawCabinet(ctx, writing, phase, mono, serif)
  else if (scene === 'notes') drawBench(ctx, writing, phase, mono)
  else drawTypewriter(ctx, writing, phase, mono)
}
