import { splat, splatGrid, splatRuns } from '../../util/splat'

// Firelight around a campfire in flat steps on 4 px cells: a pool on the ground and a smaller
// glow standing in the air over the hearth. A step is one flat warm fill, and the steps lie over
// each other, so the light rises toward the fire in three levels and has no gradient. The pool is
// one wide gaussian with a lobe low on the left and one high on the right, which keeps its outline
// off a plain ellipse. Positions are from the hearth's centre.
const cell = 4
// A blob crosses the first step at 2.06 sigma. The pool's body ends 84 px either side of the fire.
const reach = 84 / cell / 2.06
const poolSteps = [0.12, 0.38, 0.7]
const glowSteps = [0.25, 0.6]

// Blobs are [x, y, sigma x, sigma y, density], the centre in pixels and the sigmas in cells.
const steps = (
  blobs: number[][],
  thresholds: number[],
  grid = splatGrid(cell, -144, -64, 144, 56),
) => {
  for (const [x, y, sx, sy, density] of blobs) splat(grid, x, y, sx, sy, 0, density)
  return thresholds
    .map(
      (threshold, index) =>
        `<path class="trail-firelight-step${index === thresholds.length - 1 ? ' trail-firelight-core' : ''}" d="${splatRuns(grid, threshold)}"/>`,
    )
    .join('')
}

// The fire flickers by one cell of reach: a narrow, a rest and a wide pool, one shown at a time.
const pool = (breath: number) => {
  const sx = reach + breath * 0.5
  const sy = (sx * 30) / 84
  return `<g class="trail-firelight-frame">${steps(
    [
      [0, 7, sx, sy, 1],
      [-2.2 * sx * cell, 7 + 1.2 * sy * cell, 0.45 * sx, 0.5 * sy, 0.16],
      [2.6 * sx * cell, 7 - 0.6 * sy * cell, 0.4 * sx, 0.45 * sy, 0.14],
    ],
    poolSteps,
  )}</g>`
}

// A tent's lamp lights a low pool on the ground in two faint steps on 2 px cells, 30 px either
// side of its centre. campfire.ts lays it under each tent.
export const lanternPool = steps([[0, 0, 11, 3, 1]], [0.38, 0.7], splatGrid(2, -40, -16, 40, 16))

export const trailFirelight = `<g class="trail-firelight" aria-hidden="true">
      <g class="trail-firelight-halo">${steps([[0, -9, reach * 0.62, reach * 0.5, 1]], glowSteps)}</g>
      <g class="trail-firelight-pool">${[-1, 0, 1].map(pool).join('')}</g>
    </g>`
