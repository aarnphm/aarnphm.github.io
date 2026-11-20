// Gaussian density on a grid of square cells. Blobs add, so their order does not matter, and the
// sum resolves to a few flat steps. The trail's mist banks and firelight pool share this kernel.

// exp(-q / 2) for q in [0, 9): a blob ends at three sigma.
const falloff = new Float32Array(257)
for (let index = 0; index <= 256; index++) falloff[index] = Math.exp((-0.5 * index * 9) / 256)

export type SplatGrid = {
  cell: number
  // The grid's first cell, counted from the origin, so grids of one cell size line up.
  gx: number
  gy: number
  w: number
  h: number
  tau: Float32Array
}

// A grid of `cell` px cells over a rectangle of pixels.
export function splatGrid(cell: number, x0: number, y0: number, x1: number, y1: number): SplatGrid {
  const gx = Math.floor(x0 / cell)
  const gy = Math.floor(y0 / cell)
  const w = Math.ceil(x1 / cell) - gx
  const h = Math.ceil(y1 / cell) - gy
  return { cell, gx, gy, w, h, tau: new Float32Array(w * h) }
}

// Adds `density` at a centre in pixels, falling off over sigmas given in cells. `slope` shears the
// long axis (rise per cell of run), which keeps the blob a gaussian with its edge on long steps.
export function splat(
  grid: SplatGrid,
  px: number,
  py: number,
  sx: number,
  sy: number,
  slope: number,
  density: number,
) {
  const cx = px / grid.cell - grid.gx
  const cy = py / grid.cell - grid.gy
  const rx = 3 * sx
  const ry = 3 * sy + Math.abs(slope) * rx
  const xa = Math.max(0, Math.floor(cx - rx))
  const xb = Math.min(grid.w - 1, Math.ceil(cx + rx))
  const ya = Math.max(0, Math.floor(cy - ry))
  const yb = Math.min(grid.h - 1, Math.ceil(cy + ry))
  const ix = 1 / (sx * sx)
  const iy = 1 / (sy * sy)
  for (let y = ya; y <= yb; y++) {
    const row = y * grid.w
    for (let x = xa; x <= xb; x++) {
      const dx = x + 0.5 - cx
      const dy = y + 0.5 - cy - slope * dx
      const q = dx * dx * ix + dy * dy * iy
      if (q < 9) grid.tau[row + x] += density * falloff[(q * 28.44) | 0]
    }
  }
}

// Coverage 1 - exp(-tau) in `levels` equal flat steps. 0 is clear.
export const splatLevel = (tau: number, levels: number) =>
  tau < 0.05 ? 0 : Math.min(levels, ((1 - Math.exp(-tau)) * (levels + 1)) | 0)

// Cells at or over each threshold as one path of row runs, in pixels. Nested thresholds give
// nested shapes, so flat fills laid over each other make the steps.
export function splatRuns(grid: SplatGrid, threshold: number) {
  const { cell, gx, gy, w, h, tau } = grid
  let d = ''
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      if (tau[y * w + x] < threshold) continue
      const start = x
      while (x + 1 < w && tau[y * w + x + 1] >= threshold) x++
      d += `M${(gx + start) * cell} ${(gy + y) * cell}h${(x - start + 1) * cell}v${cell}h${(start - x - 1) * cell}Z`
    }
  return d
}
