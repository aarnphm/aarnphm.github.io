import { splat, splatGrid, type SplatGrid } from '../../util/splat'
import { subscribeVisitorTrailWeather } from '../../util/visitor-trail-weather'
import { cellCanvas, toneProbe, type CellCanvas } from './cell-canvas'
import { alpineFoot, type Landscape } from './landscape'

// Cloud shadows cross the valley floor on a sunny day that has some cloud. A shadow is three
// gaussian lobes summed on the scene's cells and cut at one threshold: one flat patch a step
// darker than the ground, with a hard edge. The canvas lies over the ground and under everything
// that stands on it, so a tree in a shadow keeps its own light and no shadow edge cuts a crown.
// Every shadow moves downwind a whole cell at a time, and the canvas is drawn again only then.
const interval = 100
const mix = 0.2
// A shadow wraps this far outside the scene, so it never pops in at an edge.
const pad = 352
// Sizes are for a scene 1024 px wide with 4 px cells: sigmas in cells. `at` is the place along
// the wind at the start and `lane` the place down the valley floor, both from 0 to 1. Lobes are
// [along, across, size] in the shadow's own sigmas. More cloud brings more of the list.
const shadows = [
  {
    at: 0.2,
    lane: 0.6,
    sigma: [26, 6.5],
    lobes: [
      [0, 0, 1],
      [0.9, -0.5, 0.7],
      [-1, 0.4, 0.6],
    ],
  },
  {
    at: 0.62,
    lane: 0.22,
    sigma: [20, 5],
    lobes: [
      [0, 0, 1],
      [-0.8, -0.5, 0.7],
      [1, 0.5, 0.55],
    ],
  },
  {
    at: 0.88,
    lane: 0.92,
    sigma: [30, 7.5],
    lobes: [
      [0, 0, 1],
      [1, 0.4, 0.7],
      [-0.9, -0.4, 0.6],
    ],
  },
  {
    at: 0.42,
    lane: 0.4,
    sigma: [16, 4.5],
    lobes: [
      [0, 0, 1],
      [0.8, 0.5, 0.6],
      [-1.1, -0.3, 0.5],
    ],
  },
]

type Floor = {
  width: number
  scale: number
  top: number
  bottom: number
  grid: SplatGrid
  // The first row of the valley floor in each column of cells.
  first: Int16Array
  canvas: CellCanvas
}

export function mountCloudShadows(scene: HTMLElement, host: HTMLElement, signal: AbortSignal) {
  const document = scene.ownerDocument
  const view = document.defaultView
  const layer = scene.querySelector<SVGGElement>('.trail-cloud-shadow')
  if (!view || !layer) return
  const reduced = view.matchMedia('(prefers-reduced-motion: reduce)')
  const readTone = toneProbe(scene, 'trail-cloud-shadow-tone')
  let terrain: Element | null = null
  let floor: Floor | null = null
  let cloud = 0.3
  let travelled = 0
  let shown = ''
  let tick = 0
  let styled = 0
  let last = 0

  const number = (name: string) => Number.parseFloat(scene.style.getPropertyValue(name)) || 0
  const count = () => (cloud < 0.08 ? 0 : cloud < 0.3 ? 2 : cloud < 0.6 ? 3 : 4)
  // A sun that casts shadows: by day, with the sky clear enough to show it.
  const casting = () =>
    scene.dataset.trailOpening === 'complete' &&
    scene.dataset.lighting === 'day' &&
    (scene.dataset.weatherMode === 'sun' || scene.dataset.weatherMode === 'quiet') &&
    number('--trail-sunlight-strength') > 0.05 &&
    count() > 0
  const moving = () =>
    !reduced.matches &&
    scene.dataset.trailVisible === 'true' &&
    scene.dataset.weatherMotion !== 'paused' &&
    !document.hidden &&
    !host.hidden

  const paint = (force: boolean) => {
    if (!floor) return
    const { grid, first, width, scale, top, bottom } = floor
    const { cell, w, h, tau } = grid
    const alpha = casting()
      ? Math.round(255 * mix * Math.min(1, number('--trail-sunlight-strength') / 0.6))
      : 0
    const moved = Math.floor(travelled / cell)
    const west = number('--trail-leaf-push-x') < 0
    const pose = alpha ? `${alpha} ${moved} ${count()} ${west}` : ''
    if (!force && pose === shown) return
    shown = pose
    tau.fill(0)
    if (alpha) {
      const span = Math.ceil((width + 2 * pad) / cell)
      for (const shadow of shadows.slice(0, count())) {
        const along = ((Math.floor(shadow.at * span) + moved) % span) * cell
        const x = west ? width + pad - along : along - pad
        const y = Math.round((top + shadow.lane * (bottom - top)) / cell) * cell
        const sx = shadow.sigma[0] * scale
        const sy = shadow.sigma[1] * scale
        for (const [ox, oy, size] of shadow.lobes)
          splat(
            grid,
            x + Math.round(ox * sx) * cell,
            y + Math.round(oy * sy) * cell,
            sx * size,
            sy * size,
            -0.03,
            1,
          )
      }
    }
    const { data } = floor.canvas.image
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        data[(y * w + x) * 4 + 3] = y >= first[x] && tau[y * w + x] >= 0.5 ? alpha : 0
    floor.canvas.repaint()
  }

  const step = (time: number) => {
    tick = 0
    if (signal.aborted || !floor || !moving() || !casting()) return
    tick = view.requestAnimationFrame(step)
    const passed = time - last
    if (passed < interval) return
    last = time
    // The clouds keep the pace of the wind aloft. A long gap between frames moves them once.
    travelled += (6 + 14 * number('--trail-wind-strength')) * Math.min(0.5, passed / 1000)
    paint(false)
  }
  const wake = () => {
    if (signal.aborted || !floor) return
    paint(false)
    if (moving() && casting()) tick ||= view.requestAnimationFrame(step)
  }

  // The terrain is drawn again on every layout; the shadows follow its floor.
  const attach = () => {
    const next = scene.querySelector<SVGGElement>('.trail-terrain[data-trail-terrain]')
    if (next === terrain && floor?.canvas.frame.isConnected) return
    terrain = next
    floor = null
    shown = ''
    layer.replaceChildren()
    const land = JSON.parse(next?.dataset.trailTerrain ?? 'null') as Pick<
      Landscape,
      'alpine' | 'relief' | 'meadowTop'
    > | null
    const height = scene.querySelector('svg')?.viewBox.baseVal.height
    if (!land?.alpine || !land.relief || !height) return
    const width = land.alpine.width
    const cell = width < 700 ? 3 : 4
    const scale = ((width / 1024) * 4) / cell
    const grid = splatGrid(cell, 0, land.alpine.base, width, height)
    const canvas = cellCanvas(layer, grid, 'trail-cloud-shadow-canvas')
    if (!canvas) return
    const { gy, w } = grid
    floor = {
      width,
      scale,
      top: land.meadowTop + 30,
      bottom: height - 24,
      grid,
      // The cast covers the two fields the terrain publishes, which are all `alpineFoot` reads.
      first: Int16Array.from({ length: w }, (_, column) =>
        Math.ceil((alpineFoot((column + 0.5) * cell, land as Landscape) + 8) / cell - gy),
      ),
      canvas,
    }
    restyle()
  }
  // Theme listeners still have scene writes to make; resolve the tone on the rendering frame.
  const restyle = () => {
    if (!floor || styled) return
    styled = view.requestAnimationFrame(() => {
      styled = 0
      if (!floor) return
      const tone = readTone()
      const { data } = floor.canvas.image
      if (tone) for (let at = 0; at < data.length; at += 4) data.set(tone.subarray(0, 3), at)
      paint(true)
      wake()
    })
  }

  subscribeVisitorTrailWeather(
    document,
    weather => {
      cloud = weather?.cloud ?? 0.3
      wake()
    },
    signal,
  )
  const looks = new view.MutationObserver(restyle)
  looks.observe(scene, { attributes: true, attributeFilter: ['data-lighting'] })
  const state = new view.MutationObserver(wake)
  state.observe(scene, {
    attributes: true,
    attributeFilter: [
      'data-weather-motion',
      'data-weather-mode',
      'data-trail-visible',
      'data-trail-opening',
    ],
  })
  document.addEventListener('themechange', restyle, { signal })
  document.addEventListener('visibilitychange', wake, { signal })
  reduced.addEventListener('change', wake, { signal })
  host.addEventListener('trail:sun', wake, { signal })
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
