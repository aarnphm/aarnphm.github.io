import { jogger } from './wrapped-jog'
import { annotate, stage, turn } from './wrapped-paint'
import { atlases, dial } from './wrapped-plates'

type Pen = CanvasRenderingContext2D
const top = 22

// A stopwatch with a running track for a rim. The runner is the second hand, one lap a minute,
// and the previous best follows as many seconds behind as it was slower.
export function drawStopwatch(
  ctx: Pen,
  { seconds, saved, sport }: { seconds: number; saved: number | null; sport: 'run' | 'bike' },
  phase: number,
  mono: string,
) {
  const put = stage(ctx, 'prs', atlases.prs)
  const run = jogger(ctx, sport)
  if (!put || !run) return
  put('scene', 0, top)
  const [[x, y], [east], [, north], pond] = dial
  const rx = east - x
  const ry = y - north
  const angle = (s: number) => (turn * s) / 60
  const at = (s: number, reach = 1): [number, number] => [
    x + reach * rx * Math.sin(angle(s)),
    y + top - reach * ry * Math.cos(angle(s)),
  ]
  // Hands are painted from above, then laid down on the dial.
  const hand = (
    name: 'hand' | 'minute',
    [cx, cy]: readonly [number, number],
    s: number,
    alpha = 1,
  ) => {
    ctx.save()
    ctx.translate(cx, cy + top)
    ctx.scale(1, ry / rx)
    put(name, 0, 0, { angle: angle(s), alpha })
    ctx.restore()
  }
  const split = seconds % 60
  const now = split + 60 * phase
  const gap = saved && saved < 60 ? saved : 0
  hand('minute', pond, Math.floor(seconds / 60))
  if (gap) hand('hand', dial[0], now - gap, 0.35)
  hand('hand', dial[0], now)

  const [flagX, flagY] = at(split, 1.2)
  const runners = [{ s: now, alpha: 1 }]
  if (gap) runners.unshift({ s: now - gap, alpha: 0.55 })
  const actors = [
    // The pole is planted on the rim at the finishing second.
    { y: flagY, draw: () => put('flag', flagX, flagY - 55) },
    ...runners.map(({ s, alpha }) => {
      const [px, py] = at(s)
      const gait = { heading: -angle(s), lap: s / 60, frames: 40, scale: 1, alpha }
      return { y: py, draw: () => run(px, py, gait) }
    }),
  ]
  for (const { draw } of actors.sort((a, b) => a.y - b.y)) draw()
  if (gap) {
    annotate(ctx, 'the pale one is', mono, 1032, 556)
    annotate(ctx, 'the old best', mono)
  } else annotate(ctx, 'a lap a minute', mono)
}
