import type { Pond } from './landscape'
import { shoreMirrors } from './pond-reflections'
import {
  pondOutside,
  pondRows,
  pondTone,
  pondTones,
  pondWaterShape,
  pondWaterTones,
  type PondMirror,
  type PondWater,
} from './pond-water-layers'

// The pond's water is one canvas over the oval the terrain draws, one scene pixel per canvas
// pixel. pond-water-layers.ts gives a tone index per art pixel; this side paints the indices in
// the theme's colours ten times a second and tells the compositor when a pose differs from the
// last one. Ice, reduced motion and a paused scene leave the terrain's flat water or a still pose.
const interval = 100
// A mirrored tree keeps this share of its own colour; the rest is the dark far water.
const kept = 0.4

export function mountPondWater(scene: HTMLElement, host: HTMLElement, signal: AbortSignal) {
  const document = scene.ownerDocument
  const view = document.defaultView
  if (!view) return { refresh() {} }
  const reduced = view.matchMedia('(prefers-reduced-motion: reduce)')
  const probe = document.createElement('canvas')
  probe.width = probe.height = 1
  const probeContext = probe.getContext('2d', { willReadFrequently: true })
  let pondGroup: SVGGElement | null = null
  let frame: SVGForeignObjectElement | null = null
  let context: CanvasRenderingContext2D | null = null
  let image: ImageData | null = null
  let water: PondWater | null = null
  let samples: HTMLElement[] = []
  let palette: Uint8ClampedArray[] = []
  let mirrors: PondMirror[] = []
  let corner = { left: 0, top: 0 }
  let shown = new Uint8Array(0)
  let path = 0.35
  let tick = 0
  let styled = 0
  let last = 0

  const frozen = () => scene.dataset.waterFrozen === 'true'
  const moving = () =>
    !reduced.matches &&
    !frozen() &&
    scene.dataset.trailVisible === 'true' &&
    scene.dataset.weatherMotion !== 'paused' &&
    scene.dataset.trailOpening !== 'pending' &&
    !document.hidden &&
    !host.hidden

  const readPalette = () => {
    if (!probeContext) return
    palette = samples.map(sample => {
      probeContext.fillStyle = view.getComputedStyle(sample).color
      probeContext.clearRect(0, 0, 1, 1)
      probeContext.fillRect(0, 0, 1, 1)
      return probeContext.getImageData(0, 0, 1, 1).data
    })
    // The glint path lies under the sun or the moon, as far to that side as the pond stays deep.
    const pond = pondGroup?.dataset.trailPond
    const disc = scene
      .querySelector('.trail-sky-moon, .trail-sky-sun')
      ?.getAttribute('transform')
      ?.match(/translate\(\s*(-?[\d.]+)/)
    if (pond && disc) {
      const { x, rx } = JSON.parse(pond) as Pond
      path = (Number(disc[1]) - x) / rx
    }
    // The far bank's trees, as the season shows them now.
    if (!water) return
    const shore = shoreMirrors(scene, water, corner.left, corner.top)
    mirrors = shore.mirrors
    const sunk = palette[pondTone.dark]
    for (const [index, colour] of [
      [pondTone.mirror, shore.leaf],
      [pondTone.wood, shore.wood],
    ] as const)
      if (colour && sunk)
        palette[index] = Uint8ClampedArray.from(sunk, (value, channel) =>
          channel < 3 ? colour[channel] * kept + value * (1 - kept) : 255,
        )
  }

  const paint = (time: number | null, force: boolean) => {
    if (!water || !context || !image || !frame) return
    const { nx, ny, step } = water
    let changed = force
    if (frozen()) {
      if (shown.every(tone => tone === pondOutside) && !force) return
      shown.fill(pondOutside)
      changed = true
    } else {
      const style = scene.style
      const tones = pondWaterTones(water, {
        time,
        period: Number.parseFloat(style.getPropertyValue('--trail-wind-period')) || 9,
        leaves:
          scene.dataset.foliageSeason === 'autumn'
            ? Number.parseFloat(style.getPropertyValue('--trail-leaf-push-x')) < 0
              ? -1
              : 1
            : 0,
        path,
        mirrors,
      })
      for (let i = 0; i < tones.length && !changed; i++) changed = tones[i] !== shown[i]
      if (!changed) return
      shown.set(tones)
    }
    const { data } = image
    const stride = nx * step * 4
    for (let ay = 0; ay < ny; ay++) {
      const row = ay * step * stride
      for (let ax = 0; ax < nx; ax++) {
        const colour = palette[shown[ay * nx + ax]]
        for (let dx = 0; dx < step; dx++) {
          const at = row + (ax * step + dx) * 4
          if (colour) data.set(colour, at)
          else data[at + 3] = 0
        }
      }
      for (let dy = 1; dy < step; dy++) data.copyWithin(row + dy * stride, row, row + stride)
    }
    context.putImageData(image, 0, 0)
    frame.dispatchEvent(new Event('trail:canopy-paint', { bubbles: true }))
  }

  const step = (time: number) => {
    tick = 0
    if (signal.aborted || !moving() || !frame?.isConnected) return
    tick = view.requestAnimationFrame(step)
    if (time - last < interval) return
    last = time
    paint(time / 1000, false)
  }
  const wake = () => {
    if (!tick && water && moving()) tick = view.requestAnimationFrame(step)
  }

  // The terrain is drawn again on every layout; the canvas goes into the new pond.
  const attach = () => {
    const next = scene.querySelector<SVGGElement>('.trail-pond[data-pond-grid]')
    if (next === pondGroup && frame?.isConnected) return
    pondGroup = next
    frame = null
    water = null
    const surface = next?.querySelector<SVGGElement>('.trail-pond-surface')
    if (!next || !surface) return
    const pond = JSON.parse(next.dataset.trailPond ?? 'null') as Pond | null
    const grid = Number(next.dataset.pondGrid)
    if (!pond || !(grid > 0)) return
    const left = pond.x - pond.rx
    const top = pond.y - pond.ry
    corner = { left, top }
    // A lily pad is five columns of two pixels drawn from four pixels left of its place, and its
    // last row ends four pixels below it.
    const pads = [...next.querySelectorAll<SVGGElement>('.trail-pond-lily')].map(pad => ({
      x: Number(pad.dataset.groundX) - 4 - left,
      y: Number(pad.dataset.groundY) + 4 - top,
      width: 10,
    }))
    water = pondWaterShape(pondRows(pond, 0, grid), grid, pads)
    const canvas = document.createElement('canvas')
    canvas.width = water.nx * water.step
    canvas.height = water.ny * water.step
    canvas.className = 'trail-pond-canvas'
    context = canvas.getContext('2d')
    image = new ImageData(canvas.width, canvas.height)
    for (let at = 3; at < image.data.length; at += 4) image.data[at] = 255
    shown = new Uint8Array(water.nx * water.ny).fill(pondOutside)
    samples = Array.from({ length: pondTones }, (_, index) => {
      const sample = document.createElement('span')
      sample.hidden = true
      sample.style.color = `var(--trail-pond-${index})`
      return sample
    })
    frame = document.createElementNS('http://www.w3.org/2000/svg', 'foreignObject')
    frame.setAttribute('class', 'trail-pond-water')
    frame.setAttribute('x', String(left))
    frame.setAttribute('y', String(top))
    frame.setAttribute('width', String(canvas.width))
    frame.setAttribute('height', String(canvas.height))
    frame.append(canvas, ...samples)
    surface.after(frame)
    readPalette()
    paint(null, true)
    wake()
  }
  // Theme listeners still have scene writes to make; resolve the colours on the rendering frame.
  const restyle = () => {
    if (!frame || styled) return
    styled = view.requestAnimationFrame(() => {
      styled = 0
      if (!frame?.isConnected) return
      readPalette()
      paint(moving() ? last / 1000 : null, true)
      wake()
    })
  }

  const looks = new view.MutationObserver(restyle)
  looks.observe(scene, {
    attributes: true,
    attributeFilter: [
      'data-lighting',
      'data-foliage-season',
      'data-season-phase',
      'data-water-frozen',
    ],
  })
  const state = new view.MutationObserver(wake)
  state.observe(scene, {
    attributes: true,
    attributeFilter: ['data-weather-motion', 'data-trail-visible', 'data-trail-opening'],
  })
  document.addEventListener('themechange', restyle, { signal })
  document.addEventListener('visibilitychange', wake, { signal })
  reduced.addEventListener('change', restyle, { signal })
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
  // The forest was drawn again: the bank's trees may have changed.
  return { refresh: restyle }
}
