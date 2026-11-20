import { splat, splatGrid, splatLevel, type SplatGrid } from '../../util/splat'
import { cellCanvas, toneProbe, type CellCanvas } from './cell-canvas'
import { alpineFoot, type Landscape } from './landscape'

// Two banks of mist cross the valley between its depths: one at the foot of the mountains, behind
// the valley floor, and one over the far meadow, in front of the far trees. A bank is six streaks,
// each a long gaussian with two lobes, summed on a grid of cells and resolved to three flat steps
// toward one pale tone. A streak moves a whole cell at a time and its lobes shift only on such a
// step, so a bank slides rigidly, its outline changes only as streaks pass each other, and it is
// drawn again only when a streak steps. The canvas holds one pixel per cell.
const levels = 3
const interval = 100
// A streak's lobes as [along, across, size], in the streak's own sigmas.
const lobes = [
  [0, 0, 1],
  [1.15, -0.55, 0.6],
  [-1.3, 0.5, 0.5],
]
// Sizes are for a scene 1024 px wide with 4 px cells: sigmas in cells, the rest in pixels. `top`
// and `bottom` bound the canvas from the alpine base, and `line` is the bank's height at a column
// whose valley crest is `foot`.
const shapes = [
  {
    layer: 'mist-foot',
    mix: 0.34,
    sigma: [14, 26],
    spread: 15,
    density: 3.2,
    speed: 3.5,
    top: -48,
    bottom: 40,
    line: (foot: number, base: number) => base + 7 + 0.45 * (foot - base - 7),
  },
  {
    layer: 'mist-meadow',
    mix: 0.3,
    sigma: [10, 20],
    spread: 12,
    density: 3,
    speed: 5.5,
    top: -32,
    bottom: 112,
    line: (foot: number) => foot + 33,
  },
]
// Streaks wrap this far outside the scene, so one never pops in at an edge.
const pad = 224

type Streak = {
  at: number
  lift: number
  speed: number
  sx: number
  sy: number
  slope: number
  density: number
  swing: number
  turn: number
}
type Bank = {
  mix: number
  line: (x: number) => number
  streaks: Streak[]
  grid: SplatGrid
  canvas: CellCanvas
  // The steps its streaks have made, and the air they were drawn in.
  pose: string
}

const hash = (seed: number) => {
  let value = Math.imul(seed ^ 0x9e3779b9, 0x85ebca6b)
  value ^= value >>> 13
  value = Math.imul(value, 0xc2b2ae35)
  value ^= value >>> 16
  return (value >>> 0) / 4294967296
}

export function mountMistBanks(scene: HTMLElement, host: HTMLElement, signal: AbortSignal) {
  const document = scene.ownerDocument
  const view = document.defaultView
  if (!view) return
  const reduced = view.matchMedia('(prefers-reduced-motion: reduce)')
  const readTone = toneProbe(scene, 'trail-mist-tone')
  let terrain: Element | null = null
  let banks: Bank[] = []
  let width = 0
  let tone = [230, 228, 217]
  let tick = 0
  let styled = 0
  let last = 0
  let opened = 0

  // The mist comes in one step at a time after the scene has opened, also while the scene is
  // still paused from its opening.
  const rise = 700
  const open = () => {
    const complete = scene.dataset.trailOpening === 'complete'
    if (complete && !opened) {
      opened = view.performance.now()
      for (let level = 1; level < levels; level++) view.setTimeout(wake, level * rise + 20)
    }
    return complete
  }
  const moving = () =>
    !reduced.matches &&
    open() &&
    scene.dataset.trailVisible === 'true' &&
    scene.dataset.weatherMotion !== 'paused' &&
    !document.hidden &&
    !host.hidden

  // Fog thickens the banks and wind thins them. The wind's period is 9 s in still air and 6 in a
  // gale. The banks go downwind.
  const air = () => {
    const style = scene.style
    const calm = ((Number.parseFloat(style.getPropertyValue('--trail-wind-period')) || 9) - 6) / 3
    return {
      amount: scene.dataset.weatherFog === 'true' ? 1.6 : 0.4 + 0.6 * calm,
      west: Number.parseFloat(style.getPropertyValue('--trail-leaf-push-x')) < 0,
    }
  }

  const fill = (bank: Bank, time: number, amount: number, west: boolean) => {
    const { grid } = bank
    const { cell } = grid
    const span = width + 2 * pad
    grid.tau.fill(0)
    for (const streak of bank.streaks) {
      const moved = Math.floor((time * streak.speed) / cell)
      const along = ((Math.floor((streak.at * span) / cell) + moved) * cell) % span
      const x = west ? width + pad - along : along - pad
      const y = bank.line(Math.min(width - 1, Math.max(0, x))) + streak.lift
      const age = (moved * cell) / streak.speed
      lobes.forEach(([ox, oy, size], index) => {
        // The lobes slide a few cells back and forth over about a minute.
        const slide = index
          ? Math.sin(Math.PI * 2 * (age / streak.swing + streak.turn + index / 3)) * 2.5
          : 0
        splat(
          grid,
          x + Math.round(ox * streak.sx + slide) * cell,
          Math.round((y + oy * streak.sy * cell) / cell) * cell,
          streak.sx * size,
          streak.sy * size,
          streak.slope,
          streak.density * amount,
        )
      })
    }
  }

  const paint = (time: number | null, force: boolean) => {
    const { amount, west } = air()
    for (const bank of banks) {
      const { grid } = bank
      const cap = reduced.matches
        ? levels
        : Math.min(levels, 1 + Math.floor((view.performance.now() - opened) / rise))
      const pose =
        time === null
          ? ''
          : `${cap} ${amount.toFixed(2)} ${west} ${bank.streaks.map(streak => Math.floor((time * streak.speed) / grid.cell))}`
      if (!force && pose === bank.pose) continue
      bank.pose = pose
      if (time === null) grid.tau.fill(0)
      else fill(bank, time, amount, west)
      const { data } = bank.canvas.image
      for (let index = 0; index < grid.tau.length; index++) {
        data[index * 4] = tone[0]
        data[index * 4 + 1] = tone[1]
        data[index * 4 + 2] = tone[2]
        data[index * 4 + 3] = Math.round(
          (255 * bank.mix * Math.min(cap, splatLevel(grid.tau[index], levels))) / levels,
        )
      }
      bank.canvas.repaint()
    }
  }

  const step = (time: number) => {
    tick = 0
    if (signal.aborted || !moving() || !banks.length) return
    tick = view.requestAnimationFrame(step)
    if (time - last < interval) return
    last = time
    paint(time / 1000, false)
  }
  // A closed or opening scene has no mist. A paused one keeps one pose; one that is out of sight
  // keeps what it has.
  const wake = () => {
    if (signal.aborted || !banks.length) return
    if (moving()) tick ||= view.requestAnimationFrame(step)
    else if (!open()) paint(null, false)
    else if (reduced.matches || scene.dataset.weatherMotion === 'paused') paint(last / 1000, false)
  }

  // The terrain is drawn again on every layout; the banks follow its mountains.
  const attach = () => {
    const next = scene.querySelector<SVGGElement>('.trail-terrain[data-trail-terrain]')
    if (next === terrain && banks.every(bank => bank.canvas.frame.isConnected)) return
    terrain = next
    banks = []
    for (const layer of scene.querySelectorAll('.trail-mist')) layer.replaceChildren()
    if (!next) return
    const land = JSON.parse(next.dataset.trailTerrain ?? 'null') as Pick<
      Landscape,
      'alpine' | 'relief'
    > | null
    if (!land?.alpine || !land.relief) return
    width = land.alpine.width
    const cell = width < 700 ? 3 : 4
    const scale = ((width / 1024) * 4) / cell
    const { base } = land.alpine
    shapes.forEach((shape, at) => {
      const layer = scene.querySelector<SVGGElement>(
        `.trail-mist[data-trail-layer="${shape.layer}"]`,
      )
      const grid = splatGrid(cell, 0, base + shape.top * scale, width, base + shape.bottom * scale)
      const canvas = layer && cellCanvas(layer, grid, 'trail-mist-canvas')
      if (!canvas) return
      const streaks = Array.from({ length: 6 }, (_, index): Streak => {
        const roll = (salt: number) => hash((at + 1) * 4096 + index * 16 + salt)
        const sx = (shape.sigma[0] + (shape.sigma[1] - shape.sigma[0]) * roll(1)) * scale
        return {
          at: (index + 0.8 * roll(0)) / 6,
          lift: (roll(6) - 0.5) * 2 * shape.spread * scale,
          // Two speed groups, so the streaks pass each other.
          speed: shape.speed * scale * (index % 2 ? 1 : 0.6),
          sx,
          sy: sx / 6,
          slope: -0.03 + (roll(2) - 0.5) * 0.04,
          // A thin streak stops at the first step; a thick one fills to a flat body.
          density: shape.density * (0.35 + 1.1 * roll(3)),
          swing: 40 + 30 * roll(4),
          turn: roll(5),
        }
      })
      banks.push({
        mix: shape.mix,
        // The cast covers the two fields the terrain publishes, which are all `alpineFoot` reads.
        line: x => shape.line(alpineFoot(x, land as Landscape), base),
        streaks,
        grid,
        canvas,
        pose: '',
      })
    })
    restyle()
  }
  // Theme listeners still have scene writes to make; resolve the tone on the rendering frame.
  const restyle = () => {
    if (!banks.length || styled) return
    styled = view.requestAnimationFrame(() => {
      styled = 0
      tone = [...(readTone() ?? tone)]
      paint(open() ? last / 1000 : null, true)
      wake()
    })
  }

  const looks = new view.MutationObserver(restyle)
  looks.observe(scene, {
    attributes: true,
    attributeFilter: ['data-lighting', 'data-weather-fog', 'data-foliage-season'],
  })
  const state = new view.MutationObserver(wake)
  state.observe(scene, {
    attributes: true,
    attributeFilter: ['data-weather-motion', 'data-trail-visible', 'data-trail-opening'],
  })
  document.addEventListener('themechange', restyle, { signal })
  document.addEventListener('visibilitychange', wake, { signal })
  reduced.addEventListener('change', wake, { signal })
  host.addEventListener('trail:prepare', attach, { signal })
  host.addEventListener('trail:ready', attach, { signal })
  host.addEventListener('trail:open', wake, { signal })
  signal.addEventListener(
    'abort',
    () => {
      looks.disconnect()
      state.disconnect()
      view.cancelAnimationFrame(tick)
      view.cancelAnimationFrame(styled)
    },
    { once: true },
  )
  attach()
}
