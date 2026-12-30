import { annotate, stage } from './wrapped-paint'
import { atlases, road } from './wrapped-plates'

type Pen = CanvasRenderingContext2D
const top = 32
// The road runs a little downhill on the page, and so does what is painted on it.
const slope = 0.057
const strides = 12
const numerals = {
  '0': 'road-0',
  '1': 'road-1',
  '2': 'road-2',
  '3': 'road-3',
  '4': 'road-4',
  '5': 'road-5',
  '6': 'road-6',
  '7': 'road-7',
  '8': 'road-8',
  '9': 'road-9',
  ':': 'road-colon',
} as const
const isNumeral = (key: string): key is keyof typeof numerals => Object.hasOwn(numerals, key)

// Two shoes on one road, each with its pace painted in its own lane. The quicker shoe takes
// more strides per loop, in proportion to the paces.
export function drawRacePace(
  ctx: Pen,
  { gain, splits, unit }: { gain: number; splits: [string | null, string]; unit: string },
  phase: number,
  mono: string,
) {
  const put = stage(ctx, 'pace', atlases.pace)
  if (!put) return
  put('scene', 0, top)

  const letter = (text: string, x: number, [laneX, laneY]: readonly [number, number]) => {
    // Five characters have to leave the shoe behind them some room.
    const scale = text.length > 4 ? 0.8 : 1
    let at = x
    let wide = 0
    for (const key of text) {
      if (!isNumeral(key)) continue
      const width = (key === ':' ? 52 : 98) * scale
      at += (wide + width) / 2
      put(numerals[key], at, laneY + top + (at - laneX) * slope, { scale })
      wide = width
    }
  }
  const run = (shoe: 'race' | 'best', x: number, y: number, scale: number, steps: number) => {
    const stride = phase * steps
    const lift = Math.abs(Math.sin(stride * Math.PI))
    ctx.fillStyle = `rgba(28, 36, 92, ${0.36 - 0.12 * lift})`
    ctx.beginPath()
    ctx.ellipse(x + 6, y + 98 * scale, (222 - 16 * lift) * scale, 21 * scale, slope, 0, 2 * Math.PI)
    ctx.fill()
    for (let i = 0; i < 4; i++) {
      const t = (stride + i * 0.27 + 0.4) % 1
      put(`streak-${shoe}`, x - (262 + 96 * t) * scale, y + (i * 36 - 44) * scale, {
        sx: 0.5 + 0.35 * (i % 2),
        sy: 0.9,
        angle: slope,
        alpha: Math.sin(t * Math.PI),
      })
    }
    put(`shoe-${shoe}`, x, y - 12 * lift, {
      scale,
      angle: -0.14 + 0.03 * Math.sin(stride * 2 * Math.PI),
    })
  }

  const [earlier, best] = splits
  if (earlier) {
    letter(earlier, 640, road[1])
    run('race', 318, 226, 0.86, strides)
  }
  letter(best, 34, road[3])
  run('best', 752, 424, 0.92, Math.round(strides * gain))
  annotate(ctx, `minutes per ${unit}`, mono)
}
