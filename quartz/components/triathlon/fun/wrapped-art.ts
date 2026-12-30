import type { WrappedYear } from '../../../util/triathlon-wrapped'
import type { WrappedStory } from './wrapped-stories'
import { meadow, park, pool, shore } from './wrapped-outdoors'
import { ducklings, laundry, planet, street } from './wrapped-town'

export interface WrappedPalette {
  paper: string
  ink: string
  swim: string
  bike: string
  run: string
  accent: string
}

/** Phase 0 is always a finished picture: it is what a still print and reduced motion show. */
export function drawWrappedArt(
  ctx: CanvasRenderingContext2D,
  story: WrappedStory,
  year: WrappedYear,
  phase: number,
  mono: string,
): void {
  ctx.save()
  switch (story.id) {
    case 'year':
      meadow(ctx, year, phase, mono)
      break
    case 'swim':
      pool(ctx, year, phase, mono)
      break
    case 'run':
      shore(ctx, year, phase, mono)
      break
    case 'park':
      park(ctx, year, phase, mono)
      break
    case 'mix':
      laundry(ctx, year, phase, mono)
      break
    case 'streak':
      ducklings(ctx, year, phase, mono)
      break
    case 'peak':
      planet(ctx, year, phase, mono)
      break
    case 'week':
      street(ctx, story, phase, mono)
  }
  ctx.restore()
}
