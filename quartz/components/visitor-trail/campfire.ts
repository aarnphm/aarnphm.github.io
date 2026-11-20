import { splat, splatGrid, type SplatGrid } from '../../util/splat'
import { lanternPool } from './firelight'
import { gustArrival, gusts, gustWeight, sumWind, windAcross, windTables } from './wind-field'

// What a burning campfire adds around it: a plume of smoke, and its light on those who sit by it.
// The smoke is puffs of gaussian density on the flame's own 3 px cells. A puff leaves the flame's
// tip small, climbs, spreads and thins, and leans downwind; a gust bends the column from its foot
// and the bend climbs it. The sum is cut at one threshold to flat cells in three ages of tone,
// each with a lit edge up and left and a shaded one down and right. A cell is drawn when two of
// three poses in a row have it, so an edge never blinks for one pose.
const cell = 3
const puffs = 10
// Seconds a puff lives. Its density falls under the threshold at about 0.7 of that.
const life = 22
const hz = 10
const threshold = 1 / 6
// The flame is seven cells by eight; this is its top left corner from the hearth's centre.
const flame = { x: -10.5, y: -24 }
// The grid in cells from that corner: the plume climbs 30 cells and leans up to 45.
const span = { left: -48, right: 55, top: -36, bottom: 0 }
const rise = 120
// Seconds a gust's bend takes to climb the column.
const climb = 2.5
// Tone per age and part: [lit edge, body, shaded edge] of the embers' brown, then two greys.
const tones = [
  [0, 0, 1],
  [2, 3, 4],
  [3, 3, 4],
]

type Camp = {
  element: SVGGElement
  site: string
  x: number
  y: number
  seed: number
  // Density at the previous, the current and the next pose, and the same weighted by age.
  tau: SplatGrid[]
  aged: SplatGrid[]
  pose: number
  frame: SVGForeignObjectElement
  context: CanvasRenderingContext2D
  image: ImageData
  shown: Uint8Array
  weights: number[]
  arrivals: number[]
}

const hash = (seed: number) => {
  let value = Math.imul(seed ^ 0x9e3779b9, 0x85ebca6b)
  value ^= value >>> 13
  value = Math.imul(value, 0xc2b2ae35)
  value ^= value >>> 16
  return (value >>> 0) / 4294967296
}
const snap = (value: number) => Math.round(value / cell) * cell

export function mountCampfires(scene: HTMLElement, host: HTMLElement, signal: AbortSignal) {
  const document = scene.ownerDocument
  const view = document.defaultView
  const layer = scene.querySelector<SVGGElement>('.trail-plumes')
  if (!view || !layer) return
  const reduced = view.matchMedia('(prefers-reduced-motion: reduce)')
  const samples = Array.from({ length: 5 }, (_, index) => {
    const sample = document.createElement('span')
    sample.hidden = true
    sample.style.color = `var(--trail-plume-${index})`
    return sample
  })
  scene.append(...samples)
  const probe = document.createElement('canvas')
  probe.width = probe.height = 1
  const probeContext = probe.getContext('2d', { willReadFrequently: true })
  let palette: Uint8ClampedArray[] = []
  let camps: Camp[] = []
  // When each site's fire began to burn and when it went out, in seconds on the frame clock. A
  // puff shows if the fire burned when it left the flame.
  const burns = new Map<string, { from: number; until: number }>()
  let wind = { key: '', strength: 0, x: 1, y: 0, ...windTables(9) }
  let tick = 0
  let styled = 0
  let last = 0

  const number = (name: string) => Number.parseFloat(scene.style.getPropertyValue(name)) || 0
  const open = () => scene.dataset.trailOpening === 'complete'
  const moving = () =>
    !reduced.matches &&
    open() &&
    scene.dataset.trailVisible === 'true' &&
    scene.dataset.weatherMotion !== 'paused' &&
    !document.hidden &&
    !host.hidden
  const burning = (camp: SVGGElement) =>
    camp.dataset.fireState === 'burning' &&
    camp.dataset.campPhase !== 'empty' &&
    scene.dataset.fireWeather !== 'wet'

  // The wind where each fire stands: how far the plume leans, and the gusts that bend it.
  const readWind = () => {
    const lagX = number('--trail-leaf-lag-x')
    const lagY = number('--trail-leaf-lag-y')
    const period = number('--trail-wind-period') || 9
    const strength = number('--trail-wind-strength')
    const key = `${lagX} ${lagY} ${period} ${strength}`
    if (key === wind.key) return
    const pace = Math.hypot(lagX, lagY)
    wind = {
      key,
      strength,
      x: pace ? lagX / pace : 1,
      y: pace ? lagY / pace : 0,
      ...windTables(period),
    }
    const box = scene.querySelector('svg')?.viewBox.baseVal
    for (const camp of camps) {
      const across = windAcross(
        camp.x,
        camp.y,
        wind.x,
        wind.y,
        box?.width || 1024,
        box?.height || 768,
      )
      const travel = camp.x * lagX + camp.y * lagY
      camp.weights = gusts.map(gust => gustWeight(gust, across))
      camp.arrivals = gusts.map(gust => gustArrival(gust, wind.loop, travel))
      camp.pose = Number.NaN
    }
  }

  // The puffs in the air at `time`, in pixels from the flame's corner.
  const fill = (camp: Camp, tau: SplatGrid, aged: SplatGrid, time: number) => {
    tau.tau.fill(0)
    aged.tau.fill(0)
    const burn = burns.get(camp.site)
    if (!burn) return
    const reach = 20 + 110 * wind.strength
    const lift = rise * (1 - 0.35 * wind.strength)
    for (let puff = 0; puff < puffs; puff++) {
      const clock = time / life + puff / puffs
      const lap = Math.floor(clock)
      const age = clock - lap
      const born = time - age * life
      if (born < burn.from || born >= burn.until) continue
      const roll = (salt: number) => hash(camp.seed + puff * 131 + lap * 17 + salt)
      const gust = Math.min(
        1,
        sumWind(wind.breeze, wind.loop, time, camp.weights, camp.arrivals, climb * age),
      )
      const lean = reach * age ** 1.6 * (0.7 + 0.6 * gust)
      const side = (puff % 2 ? 1 : -1) * (1.5 + 4.5 * roll(0)) * age
      const x = snap(10.5 + lean * wind.x + side)
      const y = snap(-3 - lift * age ** 1.3 + lean * wind.y * 0.3)
      const sigma = (0.47 + 1.53 * age) * (0.85 + 0.3 * roll(1))
      const wide = 1 + 0.6 * age
      const density = (1 - age) ** 1.4 * Math.min(1, age / 0.02)
      const turn = Math.PI * 2 * roll(2)
      const lobeX = x + snap(Math.cos(turn) * sigma * wide * 0.9 * cell)
      const lobeY = y - snap(Math.abs(Math.sin(turn)) * sigma * 0.8 * cell)
      for (const [grid, weight] of [
        [tau, density],
        [aged, density * age],
      ] as const) {
        splat(grid, x, y, sigma * wide, sigma, 0, weight)
        splat(grid, lobeX, lobeY, sigma * wide * 0.6, sigma * 0.6, 0, weight)
      }
    }
  }

  const paint = (camp: Camp, time: number | null, force: boolean) => {
    const pose = time === null ? Number.NaN : Math.floor(time * hz)
    if (time === null) for (const grid of camp.tau) grid.tau.fill(0)
    else if (pose === camp.pose + 1) {
      // One pose on: the next pose becomes the current one, and only the new next is filled.
      camp.tau.push(camp.tau.shift()!)
      camp.aged.push(camp.aged.shift()!)
      fill(camp, camp.tau[2], camp.aged[2], (pose + 1) / hz)
    } else if (pose !== camp.pose || force)
      for (let at = 0; at < 3; at++) fill(camp, camp.tau[at], camp.aged[at], (pose - 1 + at) / hz)
    else return
    camp.pose = pose
    const [a, b, c] = camp.tau
    const { w, h } = b
    const age = camp.aged[1].tau
    const on = new Uint8Array(w * h)
    for (let index = 0; index < on.length; index++)
      on[index] =
        +(a.tau[index] > threshold) + +(b.tau[index] > threshold) + +(c.tau[index] > threshold) > 1
          ? 1
          : 0
    const has = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && on[y * w + x] === 1
    const next = new Uint8Array(w * h)
    let changed = force
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const index = y * w + x
        if (on[index]) {
          const mean = b.tau[index] > 0 ? age[index] / b.tau[index] : 1
          const part = !has(x - 1, y - 1) ? 0 : has(x + 1, y + 1) && has(x + 2, y + 1) ? 1 : 2
          next[index] = 1 + tones[mean < 0.12 ? 0 : mean < 0.45 ? 1 : 2][part]
        }
        if (next[index] !== camp.shown[index]) changed = true
      }
    if (!changed) return
    camp.shown = next
    const { data } = camp.image
    for (let index = 0; index < next.length; index++) {
      const colour = palette[next[index] - 1]
      if (colour) data.set(colour, index * 4)
      else data[index * 4 + 3] = 0
    }
    camp.context.putImageData(camp.image, 0, 0)
    camp.frame.dispatchEvent(new Event('trail:canopy-paint', { bubbles: true }))
  }

  // A fire that is out still has its last puffs in the air.
  const smoking = (time: number) =>
    camps.some(camp => (burns.get(camp.site)?.until ?? -Infinity) > time - life)

  const step = (time: number) => {
    tick = 0
    if (signal.aborted || !moving() || !smoking(time / 1000)) return
    tick = view.requestAnimationFrame(step)
    if (time - last < 1000 / hz) return
    last = time
    readWind()
    for (const camp of camps) paint(camp, time / 1000, false)
  }

  // Who the fire lights: those seated at a camp whose fire burns.
  const light = () => {
    const lit = new Set(camps.filter(camp => burning(camp.element)).map(camp => camp.site))
    for (const person of scene.querySelectorAll<SVGGElement>('[data-camp-person]')) {
      const firelit = String(
        person.dataset.pose === 'sit' && lit.has(person.dataset.campSite ?? ''),
      )
      if (person.dataset.firelit !== firelit) person.dataset.firelit = firelit
    }
  }

  const wake = () => {
    if (signal.aborted) return
    const time = view.performance.now() / 1000
    for (const camp of camps) {
      const burn = burns.get(camp.site)
      if (burning(camp.element)) {
        // A fire found burning has smoked since the scene opened, a fire lit later since then.
        if (!burn || burn.until !== Infinity)
          burns.set(camp.site, { from: open() ? time : Infinity, until: Infinity })
        else if (burn.from === Infinity && open()) burn.from = time
      } else if (burn?.until === Infinity) burn.until = time
    }
    light()
    if (moving()) {
      if (smoking(time)) tick ||= view.requestAnimationFrame(step)
    } else if (!open()) for (const camp of camps) paint(camp, null, false)
  }

  // The camps are drawn again on every layout. A tent's lamp pool is swapped here for the stepped
  // one, laid under the tent so it lights only the ground: the tent's markup is in
  // camp-community.ts, which is over the token budget and waits for its split.
  const attach = () => {
    for (const old of scene.querySelectorAll<SVGPathElement>('.trail-tent-lamp-pool')) {
      const ground = old.closest('.trail-tent')?.querySelector('.trail-tent-ground')
      if (!ground) continue
      const shift = old.transform.baseVal.numberOfItems
        ? old.transform.baseVal.getItem(0).matrix.e
        : 0
      const pool = document.createElementNS('http://www.w3.org/2000/svg', 'g')
      pool.setAttribute('class', 'trail-tent-lantern')
      pool.setAttribute('transform', `translate(${shift + 20} 4)`)
      pool.innerHTML = lanternPool
      ground.after(pool)
      old.remove()
    }
    const found = [...scene.querySelectorAll<SVGGElement>('.trail-camp[data-camp-site]')]
    if (
      found.length === camps.length &&
      camps.every(
        (camp, index) =>
          camp.element === found[index] &&
          camp.frame.isConnected &&
          camp.x === Number(found[index].dataset.groundX) + flame.x &&
          camp.y === Number(found[index].dataset.groundY) + flame.y,
      )
    )
      return wake()
    layer.replaceChildren()
    camps = found.flatMap(element => {
      const x = Number(element.dataset.groundX) + flame.x
      const y = Number(element.dataset.groundY) + flame.y
      const grid = () =>
        splatGrid(cell, span.left * cell, span.top * cell, span.right * cell, span.bottom * cell)
      const tau = [grid(), grid(), grid()]
      const { gx, gy, w, h } = tau[0]
      const canvas = document.createElement('canvas')
      canvas.width = w
      canvas.height = h
      canvas.className = 'trail-plume-canvas'
      const context = canvas.getContext('2d')
      if (!context || !Number.isFinite(x + y)) return []
      const group = document.createElementNS('http://www.w3.org/2000/svg', 'g')
      group.setAttribute('transform', `translate(${x} ${y}) scale(${cell})`)
      const frame = document.createElementNS('http://www.w3.org/2000/svg', 'foreignObject')
      frame.setAttribute('x', String(gx))
      frame.setAttribute('y', String(gy))
      frame.setAttribute('width', String(w))
      frame.setAttribute('height', String(h))
      frame.append(canvas)
      group.append(frame)
      layer.append(group)
      const site = element.dataset.campSite ?? ''
      return [
        {
          element,
          site,
          x,
          y,
          seed: (Number(site) + 1) * 7919,
          tau,
          aged: [grid(), grid(), grid()],
          pose: Number.NaN,
          frame,
          context,
          image: new ImageData(w, h),
          shown: new Uint8Array(w * h),
          weights: [],
          arrivals: [],
        },
      ]
    })
    wind.key = ''
    readWind()
    restyle()
  }
  // Theme listeners still have scene writes to make; resolve the tones on the rendering frame.
  const restyle = () => {
    if (!camps.length || styled) return
    styled = view.requestAnimationFrame(() => {
      styled = 0
      if (probeContext)
        palette = samples.map(sample => {
          probeContext.fillStyle = view.getComputedStyle(sample).color
          probeContext.clearRect(0, 0, 1, 1)
          probeContext.fillRect(0, 0, 1, 1)
          return probeContext.getImageData(0, 0, 1, 1).data
        })
      wake()
      // A paused scene keeps its pose. Without motion the plume stands whole at one instant.
      const still = reduced.matches && open()
      if (still)
        for (const camp of camps) {
          const burn = burns.get(camp.site)
          if (burn && burn.until === Infinity) burn.from = -Infinity
        }
      for (const camp of camps) paint(camp, !open() ? null : still ? life : last / 1000, true)
    })
  }

  const looks = new view.MutationObserver(restyle)
  looks.observe(scene, {
    attributes: true,
    attributeFilter: ['data-lighting', 'data-foliage-season', 'data-fire-weather'],
  })
  const state = new view.MutationObserver(wake)
  state.observe(scene, {
    attributes: true,
    subtree: true,
    attributeFilter: [
      'data-weather-motion',
      'data-trail-visible',
      'data-trail-opening',
      'data-fire-state',
      'data-camp-phase',
      'data-pose',
    ],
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
}
