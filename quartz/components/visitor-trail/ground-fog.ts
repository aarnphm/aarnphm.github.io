import type { Landscape } from './landscape'
import { splat, splatGrid, splatLevel, type SplatGrid } from '../../util/splat'
import { cellCanvas, toneProbe, type CellCanvas } from './cell-canvas'

// In fog the ground carries its own mist: low streaks on the pond, along the creek, at the foot of
// the groves and on the open meadow. A streak is a long gaussian with two lobes. It drifts
// downwind over a short reach, thin at both ends of it, and then starts again. The streaks are
// summed on the scene's cells and resolved to three flat steps toward the mist's pale tone. Each
// moves a whole cell at a time, and the canvas is drawn again only when one steps. The canvas lies
// over the ground and under everything that stands on it.
const levels = 3
const interval = 100
const mix = 0.28
// For a scene 1024 px wide with 4 px cells: sigmas in cells, the rest in pixels and seconds.
const sigma = [6, 13]
const reach = 140
const speed = 6
const density = 3.2
// Seconds between the steps of the fog's arrival.
const rise = 0.7
// A streak's lobes as [along, across, size], in the streak's own sigmas.
const lobes = [
  [0, 0, 1],
  [1.15, -0.55, 0.6],
  [-1.3, 0.5, 0.5],
]

type Streak = {
  x: number
  y: number
  sx: number
  slope: number
  density: number
  speed: number
  // Cells in its reach, and the cell it starts from.
  cells: number
  from: number
}
type Fog = { land: Landscape; grid: SplatGrid; streaks: Streak[]; canvas: CellCanvas }

const hash = (seed: number) => {
  let value = Math.imul(seed ^ 0x9e3779b9, 0x85ebca6b)
  value ^= value >>> 13
  value = Math.imul(value, 0xc2b2ae35)
  value ^= value >>> 16
  return (value >>> 0) / 4294967296
}
const smooth = (from: number, to: number, value: number) => {
  const t = Math.min(1, Math.max(0, (value - from) / (to - from)))
  return t * t * (3 - 2 * t)
}

// Where the streaks lie, as points in the scene.
function homes(land: Landscape) {
  const { pond, groves, meadowTop, width, height } = land
  const roll = (salt: number) => hash(Math.round(pond.x * 31 + pond.y) * 64 + salt)
  const creek = land.creek[0] ?? []
  return [
    ...Array.from({ length: 5 }, (_, index) => ({
      x: pond.x + (roll(index) - 0.5) * 1.8 * pond.rx,
      y: pond.y + (roll(index + 8) - 0.5) * 1.4 * pond.ry,
    })),
    ...Array.from({ length: creek.length ? 5 : 0 }, (_, index) => {
      const at = 0.15 + ((index + roll(index + 16)) / 5) * 0.8
      return creek[Math.min(creek.length - 1, Math.floor(at * creek.length))]
    }),
    ...groves.map((grove, index) => ({
      x: grove.x + (roll(index + 24) - 0.5) * grove.rx,
      y: grove.y + grove.ry * 0.7,
    })),
    ...Array.from({ length: 3 }, (_, index) => ({
      x: width * (0.1 + 0.8 * roll(index + 40)),
      y: meadowTop + 60 + Math.max(0, height - meadowTop - 110) * roll(index + 48),
    })),
  ]
}

export function mountGroundFog(
  scene: HTMLElement,
  host: HTMLElement,
  landscape: () => Landscape | undefined,
  signal: AbortSignal,
) {
  const document = scene.ownerDocument
  const view = document.defaultView
  const layer = scene.querySelector<SVGGElement>('.trail-ground-fog')
  if (!view || !layer) return
  const reduced = view.matchMedia('(prefers-reduced-motion: reduce)')
  const readTone = toneProbe(scene, 'trail-mist-tone')
  let fog: Fog | null = null
  let shown = ''
  let tick = 0
  let styled = 0
  let last = 0
  // The time the fog came down, in seconds on the frame clock.
  let since = Infinity

  const foggy = () =>
    scene.dataset.trailOpening === 'complete' && scene.dataset.weatherFog === 'true'
  const still = () => reduced.matches || scene.dataset.weatherMotion === 'paused'
  const moving = () =>
    !still() && scene.dataset.trailVisible === 'true' && !document.hidden && !host.hidden

  const paint = (time: number, force: boolean) => {
    if (!fog) return
    const { grid, streaks, canvas } = fog
    const { cell, tau } = grid
    const on = foggy()
    if (!on) since = Infinity
    else if (since === Infinity) since = still() ? -Infinity : time
    const cap = on ? Math.min(levels, 1 + Math.floor((time - since) / rise)) : 0
    const west = Number.parseFloat(scene.style.getPropertyValue('--trail-leaf-push-x')) < 0
    const steps = streaks.map(
      streak => (streak.from + Math.floor((time * streak.speed) / cell)) % streak.cells,
    )
    const pose = on ? `${cap} ${west} ${steps}` : ''
    if (!force && pose === shown) return
    shown = pose
    tau.fill(0)
    if (on)
      streaks.forEach((streak, index) => {
        const along = steps[index] / streak.cells
        const amount = smooth(0, 0.3, along) * (1 - smooth(0.7, 1, along))
        if (amount < 0.02) return
        const drift = (steps[index] - (streak.cells >> 1)) * cell
        const x = streak.x + (west ? -drift : drift)
        for (const [ox, oy, size] of lobes)
          splat(
            grid,
            x + Math.round(ox * streak.sx) * cell,
            streak.y + Math.round((oy * streak.sx) / 6) * cell,
            streak.sx * size,
            (streak.sx / 6) * size,
            streak.slope,
            streak.density * amount,
          )
      })
    const { data } = canvas.image
    for (let index = 0; index < tau.length; index++)
      data[index * 4 + 3] = Math.round(
        (255 * mix * Math.min(cap, splatLevel(tau[index], levels))) / levels,
      )
    canvas.repaint()
  }

  const step = (time: number) => {
    tick = 0
    if (signal.aborted || !fog || !moving() || !foggy()) return
    tick = view.requestAnimationFrame(step)
    if (time - last < interval) return
    last = time
    paint(time / 1000, false)
  }
  const wake = () => {
    if (signal.aborted || !fog) return
    paint(last / 1000, false)
    if (moving() && foggy()) tick ||= view.requestAnimationFrame(step)
  }

  // Every layout has its own landscape; the streaks lie on its water and at its groves.
  const attach = () => {
    const land = landscape()
    if (land === fog?.land && fog?.canvas.frame.isConnected) return
    fog = null
    shown = ''
    layer.replaceChildren()
    if (!land) return
    const cell = land.width < 700 ? 3 : 4
    const scale = ((land.width / 1024) * 4) / cell
    const grid = splatGrid(cell, 0, land.alpine.base, land.width, land.height)
    const canvas = cellCanvas(layer, grid, 'trail-mist-canvas')
    if (!canvas) return
    const snap = (value: number) => Math.round(value / cell) * cell
    const streaks = homes(land).map((home, index): Streak => {
      const roll = (salt: number) => hash(index * 16 + salt + 977)
      const cells = Math.round((reach * scale * (0.8 + 0.4 * roll(0))) / cell)
      return {
        x: snap(home.x),
        y: snap(home.y),
        sx: (sigma[0] + (sigma[1] - sigma[0]) * roll(1)) * scale,
        slope: -0.03 + (roll(2) - 0.5) * 0.04,
        density: density * (0.5 + 0.8 * roll(3)),
        // Two speed groups, so the streaks do not keep step.
        speed: speed * scale * (index % 2 ? 1 : 0.6),
        cells,
        from: Math.floor(roll(4) * cells),
      }
    })
    fog = { land, grid, streaks, canvas }
    restyle()
  }
  // Theme listeners still have scene writes to make; resolve the tone on the rendering frame.
  const restyle = () => {
    if (!fog || styled) return
    styled = view.requestAnimationFrame(() => {
      styled = 0
      if (!fog) return
      const tone = readTone()
      const { data } = fog.canvas.image
      if (tone) for (let at = 0; at < data.length; at += 4) data.set(tone.subarray(0, 3), at)
      paint(last / 1000, true)
      wake()
    })
  }

  const looks = new view.MutationObserver(restyle)
  looks.observe(scene, {
    attributes: true,
    attributeFilter: ['data-lighting', 'data-foliage-season'],
  })
  const state = new view.MutationObserver(wake)
  state.observe(scene, {
    attributes: true,
    attributeFilter: [
      'data-weather-fog',
      'data-weather-motion',
      'data-trail-visible',
      'data-trail-opening',
    ],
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
