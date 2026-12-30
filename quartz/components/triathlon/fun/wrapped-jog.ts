import { brush } from './wrapped-paint'
import { atlases } from './wrapped-plates'

type Pen = CanvasRenderingContext2D
const strides = [0, 1, 2, 1] as const
const headings = [0, 1, 2, 3, 4, 5, 6, 7] as const

interface Gait {
  /** Direction on the ground: 0 runs right, a quarter turn runs away from the viewer. */
  heading: number
  /** Position within the lap, 0 to 1, and how many frames of running fill it. */
  lap: number
  frames: number
  scale: number
  alpha?: number
}

/** Someone doing laps, placed by their feet. Undefined until the drawings have arrived. */
export function jogger(ctx: Pen, sport: 'run' | 'bike' = 'run') {
  const put = brush(ctx, 'jog', atlases.jog)
  if (!put) return
  return (x: number, y: number, { heading, lap, frames, scale, alpha = 1 }: Gait) => {
    const way = headings[((Math.round(heading / (Math.PI / 4)) % 8) + 8) % 8]
    ctx.fillStyle = `rgba(70, 84, 140, ${0.26 * alpha})`
    ctx.beginPath()
    ctx.ellipse(x + 7 * scale, y - 2, 24 * scale, 8 * scale, 0, 0, 2 * Math.PI)
    ctx.fill()
    // The drawings are centred 44 pixels above the ground.
    if (sport === 'bike') put(`ride-${way}`, x, y - 44 * scale, { scale, alpha })
    else {
      const step = Math.floor(lap * frames)
      const hop = 5 * Math.abs(Math.sin((lap * frames * Math.PI) / 2))
      put(`jog-${way}-${strides[((step % 4) + 4) % 4]}`, x, y - 44 * scale - hop, { scale, alpha })
    }
  }
}
