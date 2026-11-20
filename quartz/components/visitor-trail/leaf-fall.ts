import type { MotionTuning } from './motion-tuning'
import { trailRandom } from './random'
import { windAcross, windAt, windTables } from './wind-field'

type Leaf = {
  x: number
  y: number
  ground: number
  vx: number
  vy: number
  sway: number
  phase: number
  tone: string
  shape: number
  cell: number
  rest: number | null
}
type Source = {
  x: number
  y: number
  width: number
  height: number
  ground: number
  tones: string[]
}

// Two-frame pixel leaves: a leaf shows its face, then turns edge-on as it tumbles.
const shapes = [
  [
    ['.##', '##.'],
    ['###', '...'],
  ],
  [
    ['#.', '##', '.#'],
    ['##', '##', '..'],
  ],
  [
    ['.#.', '###', '.#.'],
    ['...', '###', '...'],
  ],
]
// Each broadleaf drops its own autumn colour; conifers keep their needles.
const kinds: Record<string, string[]> = {
  maple: ['#c03e35', '#da702c', '#c03e35', '#d0a215'],
  oak: ['#bc5215', '#8b6a48', '#a0522d'],
  aspen: ['#d0a215', '#e5b72a', '#da702c'],
  birch: ['#d0a215', '#e5b72a', '#a0af54'],
  larch: ['#d0a215', '#bc8a2c'],
  willow: ['#a0af54', '#d0a215'],
  beech: ['#bc5215', '#da702c', '#d0a215'],
}
const restLife = 24_000

// Leaves drop from each broadleaf crown, sway and tumble in whole-pixel steps, race sideways as
// the scene's gust front passes the tree, and settle on the ground around its trunk before they
// fade. The pet walking through a drift kicks the leaves up again.
export function mountLeafFall(scene: HTMLElement, signal: AbortSignal, tuning: MotionTuning) {
  const document = scene.ownerDocument
  const view = document.defaultView
  if (!view) return
  const motion = view.matchMedia('(prefers-reduced-motion: reduce)')
  const canvas = document.createElement('canvas')
  canvas.className = 'trail-leaf-fall'
  canvas.hidden = true
  canvas.setAttribute('aria-hidden', 'true')
  scene.append(canvas)
  const context = canvas.getContext('2d')
  if (!context) return canvas.remove()
  const random = trailRandom(Math.floor(Math.random() * 4294967296))
  const leaves: Leaf[] = []
  let sources: Source[] = []
  let measured = -Infinity
  let frame = 0
  let last = 0
  let pet: DOMRect | null = null
  let petRead = 0
  let sceneLeft = 0
  let sceneTop = 0

  let treeBoxes = new WeakMap<SVGGElement, DOMRect>()
  const spriteCache = new Map<string, HTMLCanvasElement>()
  const leafSprite = (tone: string, shape: number, pose: number, cell: number) => {
    const key = `${tone}:${shape}:${pose}:${cell}`
    const cached = spriteCache.get(key)
    if (cached) return cached
    const rows = shapes[shape]![pose]!
    const sprite = document.createElement('canvas')
    sprite.width = (rows[0]?.length ?? 3) * cell
    sprite.height = rows.length * cell
    const paint = sprite.getContext('2d')
    if (paint) {
      paint.fillStyle = tone
      for (let ry = 0; ry < rows.length; ry++) {
        const row = rows[ry]!
        for (let rx = 0; rx < row.length; rx++) {
          if (row.charCodeAt(rx) === 35) paint.fillRect(rx * cell, ry * cell, cell, cell)
        }
      }
    }
    spriteCache.set(key, sprite)
    return sprite
  }

  // Trees move when the forest is redrawn, so the crowns are read again every few seconds.
  const measure = (time: number) => {
    measured = time
    const bounds = scene.getBoundingClientRect()
    sceneLeft = bounds.left + view.scrollX
    sceneTop = bounds.top + view.scrollY
    const ratio = 1
    const width = Math.round(scene.clientWidth * ratio)
    const height = Math.round(scene.clientHeight * ratio)
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
      context.setTransform(ratio, 0, 0, ratio, 0, 0)
      context.imageSmoothingEnabled = false
    }
    sources = []
    for (const tree of scene.querySelectorAll<SVGGElement>('.trail-tree[data-tree]')) {
      const tones = kinds[tree.dataset.tree ?? '']
      if (!tones) continue
      let box = treeBoxes.get(tree)
      if (!box) {
        box = tree.getBBox()
        treeBoxes.set(tree, box)
      }
      const x = Number(tree.dataset.groundX)
      const ground = Number(tree.dataset.groundY)
      if (!box.width || !Number.isFinite(x) || !Number.isFinite(ground)) continue
      // The crown is the upper part of the tree's box; the trunk takes the rest.
      sources.push({
        x: x + box.x,
        y: ground + box.y,
        width: box.width,
        height: box.height * 0.55,
        ground,
        tones,
      })
    }
  }

  const wind = () => {
    const number = (name: string) => Number.parseFloat(scene.style.getPropertyValue(name)) || 0
    return {
      pushX: number('--trail-leaf-push-x'),
      gust: number('--trail-gust-strength'),
      period: number('--trail-wind-period') || 8,
      lagX: number('--trail-leaf-lag-x'),
      lagY: number('--trail-leaf-lag-y'),
      box: scene.querySelector('svg')?.viewBox.baseVal,
    }
  }
  // The same wind the crowns move to: it reaches a point after a lag set by its position. Gusts
  // shake leaves loose, and the wider breeze around each gust carries them.
  const gustAt = (
    time: number,
    x: number,
    y: number,
    air: ReturnType<typeof wind>,
    carry = false,
  ) => {
    const tables = windTables(air.period)
    const pace = Math.hypot(air.lagX, air.lagY)
    const across = pace
      ? windAcross(
          x,
          y,
          air.lagX / pace,
          air.lagY / pace,
          air.box?.width || 1024,
          air.box?.height || 768,
        )
      : 0.5
    return Math.min(
      1,
      windAt(
        carry ? tables.breeze : tables.gust,
        tables.loop,
        time / 1000,
        across,
        x * air.lagX + y * air.lagY,
      ),
    )
  }

  const step = (time: number) => {
    frame = 0
    if (signal.aborted) return
    const dt = Math.min(0.05, last ? (time - last) / 1000 : 0)
    last = time
    const visible =
      !motion.matches &&
      !document.hidden &&
      scene.dataset.trailVisible === 'true' &&
      scene.dataset.trailOpening === 'complete' &&
      scene.dataset.foliageSeason === 'autumn' &&
      scene.dataset.weatherMotion !== 'paused'
    canvas.hidden = !visible
    if (!visible) {
      leaves.length = 0
      last = 0
      canvas.width = 1
      canvas.height = 1
      measured = -Infinity
      return
    }
    // The trail's weather stamps the shared schedule's rate (world-schedule.ts).
    const rate = ((Number(scene.dataset.leafRate) || 0) * tuning.leaves) / 100
    if (rate > 0 && time - measured > 5000) measure(time)
    const air = wind()
    const left = sceneLeft - view.scrollX
    const sceneY = sceneTop - view.scrollY
    // Only trees in view drop leaves, and only that band of the canvas is redrawn.
    const top = -sceneY - 40
    const bottom = top + view.innerHeight + 80
    if (rate > 0)
      for (const tree of sources) {
        if (tree.ground < top || tree.y > bottom) continue
        const gust = gustAt(time, tree.x, tree.y, air)
        if (random() > dt * rate * (0.6 + gust * air.gust * 6)) continue
        const cell = tree.width > 26 ? 2 : 1
        leaves.push({
          x: tree.x + random() * tree.width,
          y: tree.y + random() * tree.height,
          ground: tree.ground - 2 + random() * 10,
          vx: 0,
          vy: 6 + random() * 6,
          sway: (3 + random() * 6) * cell,
          phase: random() * Math.PI * 2,
          tone: tree.tones[Math.floor(random() * tree.tones.length)]!,
          shape: Math.floor(random() * shapes.length),
          cell,
          rest: null,
        })
      }
    if (time - petRead > 200) {
      petRead = time
      pet =
        document
          .querySelector('.garden-pet:not(.garden-pet-friend) .pet-body')
          ?.getBoundingClientRect() ?? null
    }
    for (let index = leaves.length - 1; index >= 0; index--) {
      const leaf = leaves[index]!
      if (leaf.rest !== null) {
        const x = leaf.x + left
        const y = leaf.y + sceneY
        if (
          pet &&
          x > pet.left - 2 &&
          x < pet.right + 2 &&
          y > pet.bottom - 10 &&
          y < pet.bottom + 6
        ) {
          // Kicked up: a short hop away from the pet, then down again a little further on.
          leaf.rest = null
          leaf.vy = -28 - random() * 20
          leaf.vx = Math.sign(x - (pet.left + pet.right) / 2 || 1) * 60
          leaf.ground = leaf.y + random() * 4
        } else if (time - leaf.rest > restLife) {
          leaves[index] = leaves[leaves.length - 1]!
          leaves.pop()
        }
        continue
      }
      const gust = gustAt(time, leaf.x, leaf.y, air, true)
      const drift = air.pushX * gust * 40 * (0.6 + leaf.sway / 24)
      leaf.vx += (drift - leaf.vx) * Math.min(1, dt * 1.5)
      leaf.vy += (10 + leaf.sway - gust * air.gust * 14 - leaf.vy) * Math.min(1, dt * 1.2)
      leaf.phase += dt * (1.6 + gust * 3)
      leaf.x += (leaf.vx + Math.cos(leaf.phase) * leaf.sway) * dt
      leaf.y += leaf.vy * dt
      if (leaf.y >= leaf.ground) {
        leaf.y = leaf.ground
        leaf.rest = time
      }
      if (leaf.x < -20 || leaf.x > canvas.width + 20) {
        leaves[index] = leaves[leaves.length - 1]!
        leaves.pop()
      }
    }
    context.clearRect(0, top, canvas.width, bottom - top)
    for (const leaf of leaves) {
      if (leaf.y < top || leaf.y > bottom) continue
      // Resting leaves lie face up and fade; falling leaves turn edge-on for part of each sway.
      const pose = leaf.rest !== null ? 0 : Math.sin(leaf.phase * 2) > 0.3 ? 1 : 0
      const sprite = leafSprite(leaf.tone, leaf.shape, pose, leaf.cell)
      const { cell } = leaf
      const ox = Math.round(leaf.x / cell) * cell
      const oy = Math.round((leaf.y - sprite.height) / cell) * cell
      context.globalAlpha =
        leaf.rest === null ? 1 : Math.max(0, Math.min(1, (restLife - (time - leaf.rest)) / 4000))
      context.drawImage(sprite, ox, oy)
    }
    context.globalAlpha = 1
    if (rate > 0 || leaves.length) frame = view.requestAnimationFrame(step)
    else {
      last = 0
      canvas.width = 1
      canvas.height = 1
      measured = -Infinity
    }
  }
  // A hidden page never runs its frames, so the fall waits for the page to show again.
  const wake = () => {
    if (!frame && !signal.aborted && !document.hidden) frame = view.requestAnimationFrame(step)
  }
  document.addEventListener('visibilitychange', wake, { signal })
  motion.addEventListener('change', wake, { signal })
  scene.addEventListener('trail:motion-tuning', wake, { signal })
  const refreshSources = () => {
    measured = -Infinity
    treeBoxes = new WeakMap()
    wake()
  }
  scene.addEventListener('trail:tuning-commit', refreshSources, { signal })
  scene.addEventListener('trail:reflow', refreshSources, { signal })

  // A change of season, a shown trail or resumed motion starts the fall again.
  const watch = new MutationObserver(wake)
  watch.observe(scene, {
    attributes: true,
    attributeFilter: [
      'data-foliage-season',
      'data-trail-visible',
      'data-weather-motion',
      'data-trail-opening',
    ],
  })
  view.addEventListener(
    'resize',
    () => {
      measured = -Infinity
      leaves.length = 0
    },
    { signal },
  )
  wake()
  signal.addEventListener(
    'abort',
    () => {
      view.cancelAnimationFrame(frame)
      watch.disconnect()
      canvas.width = 1
      canvas.height = 1
      spriteCache.clear()
      canvas.remove()
    },
    { once: true },
  )
}
