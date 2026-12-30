import type { Sport } from '../../../plugins/stores/strava'
import type { WrappedYear } from '../../../util/triathlon-wrapped'
import type { WrappedStory } from './wrapped-stories'
import { annotate, pencil, stage, trail, turn } from './wrapped-paint'
import { atlases, plots, pond } from './wrapped-plates'

type Pen = CanvasRenderingContext2D
type Day = WrappedYear['days'][number]
const sports = ['swim', 'bike', 'run'] as const
const busiest = (day: Day) => sports.reduce((a, b) => (day[b] > day[a] ? b : a))

// One duckling per day, hatted for that day's main sport. Day one swims last.
const stream = trail(pond)

export function ducklings(ctx: Pen, year: WrappedYear, phase: number, mono: string) {
  const put = stage(ctx, 'streak', atlases.streak)
  if (!put) return
  const top = 44
  put('scene', 0, top)
  const { start, end, count } = year.streak
  const days = year.days.filter(day => day.date >= start && day.date <= end).reverse()
  const paddle = 7 * Math.sin(phase * turn)
  const lead = stream.length - 175
  const gap = Math.min(104, (lead - 150) / count)
  const scale = Math.max(0.35, Math.min(1.25, gap / 66))
  const swim = (at: number, i: number) => {
    const spot = stream.walk(at + paddle)
    const bob = Math.sin(2 * phase * turn - i * 0.9)
    return { ...spot, y: spot.y + top + 2 * bob, rock: 0.045 * bob }
  }
  const wake = (x: number, y: number, size: number, face: number) => {
    ctx.beginPath()
    ctx.ellipse(x - 6 * face * size, y + 5 * size, 35 * size, 8 * size, 0, 0, turn)
    ctx.strokeStyle = 'rgba(255,255,255,.7)'
    ctx.lineWidth = 3 * size
    ctx.stroke()
  }
  for (const [i, day] of days.entries()) {
    const { x, y, angle, rock } = swim(lead - 96 - gap * (i + 0.35), i + 1)
    const left = Math.cos(angle) < 0
    wake(x, y, scale, left ? -1 : 1)
    put(`duck-${busiest(day)}-${left ? 'l' : 'r'}`, x, y - 14 * scale, { scale, angle: rock })
  }
  const mother = swim(lead, 0)
  wake(mother.x, mother.y - 1, 1.7, 1)
  put('mother-r', mother.x, mother.y - 28, { scale: 1.12, angle: mother.rock * 0.6 })
  annotate(ctx, `${count} ducklings, one per day`, mono)
}

// Each piece on the line is a day with more than one sport. Two lines fill up, then the basket does.
const perLine = 8
// How far the middle of each frame hangs below the rope.
const drop: Record<string, number> = {
  'wash-run-1': 58,
  'wash-swim-0': 73,
  'wash-swim-2': 73,
  'wash-bike-0': 73,
  'wash-bike-1': 73,
  'wash-run-0': 73,
}

export function laundry(ctx: Pen, year: WrappedYear, phase: number, mono: string) {
  const put = stage(ctx, 'mix', atlases.mix)
  if (!put) return
  put('scene', 0, 36)
  const mixed = year.days.filter(day => sports.filter(sport => day[sport]).length > 1)
  const hung = mixed.slice(0, 2 * perLine)
  const used = { swim: 0, bike: 0, run: 0 }
  const pieces = hung.map((day, i) => {
    const worn = sports.filter(sport => day[sport])
    const sport = worn[i % worn.length]
    return `wash-${sport}-${(used[sport]++ % 3) as 0 | 1 | 2}` as const
  })
  put(mixed.length > hung.length ? 'basket' : 'basket-empty', 906, 520, { scale: 1.08 })
  for (const row of [0, 1]) {
    const items = pieces.slice(row * perLine, (row + 1) * perLine)
    const [y0, y1] = row ? [316, 354] : [120, 158]
    const breeze = Math.sin(phase * turn + row * 1.3)
    const rope = (t: number) => y0 + (y1 - y0) * t + (30 + 4 * breeze) * 4 * t * (1 - t)
    ctx.beginPath()
    for (let t = 0; t <= 1.001; t += 0.04) ctx.lineTo(58 + 978 * t, rope(t))
    for (const [color, width] of [
      ['#9a7350', 5],
      ['#e9cfae', 2],
    ] as const) {
      ctx.strokeStyle = color
      ctx.lineWidth = width
      ctx.stroke()
    }
    const spacing = Math.min(118, 940 / Math.max(1, items.length))
    for (const [i, name] of items.entries()) {
      const x = 540 + (i - (items.length - 1) / 2) * spacing - (row ? 26 : 0)
      const y = rope((x - 58) / 978)
      // A gust runs down the line and each piece answers late.
      const wind =
        Math.sin(phase * turn - i * 0.75 - row) + 0.35 * Math.sin(3 * phase * turn - i * 1.9)
      ctx.save()
      ctx.translate(x, y - 2)
      ctx.transform(1, 0, -0.1 * wind, 1 - 0.02 * Math.abs(wind), 0, 0)
      put(name, 0, drop[name] ?? 63)
      ctx.restore()
      for (const side of [-1, 1]) put('peg', x + side * 26, y, { angle: side * 0.05 })
    }
  }
  const rest = mixed.length - hung.length
  const line = `${hung.length} days on the line`
  annotate(ctx, rest ? `${line}, ${rest} in the basket` : line, mono, 690, 584)
}

// A day going round under one rider: daylight for the time spent moving, night for the rest.
export function planet(ctx: Pen, year: WrappedYear, phase: number, mono: string) {
  const put = stage(ctx, 'peak', atlases.peak)
  const day = year.days.find(({ date }) => date === year.peak.date)
  if (!put || !day) return
  const [x, y, scale, radius] = [540, 362, 0.92, 170]
  const share = Math.min(1, year.peak.seconds / 86_400)
  // Opens a third of the way into the effort, with the rider in daylight.
  const now = (phase + share / 3) % 1
  const angle = -now * turn
  const orbit = (at: number) => [
    x + 290 * Math.sin(at * turn + angle),
    y - 220 * Math.cos(at * turn + angle),
  ]
  const [sunX, sunY] = orbit(share / 2)
  const [moonX, moonY] = orbit((1 + share) / 2)
  // Small enough that the tower and the setting sun clear the torn edge.
  ctx.save()
  ctx.translate(x, 350)
  ctx.scale(0.9, 0.9)
  ctx.translate(-x, -y)
  put('sun', sunX, sunY, { scale: 0.92 })
  if (share < 0.98) put('moon', moonX, moonY, { scale: 0.85 })
  put('planet-night', x, y, { scale, angle })
  ctx.save()
  ctx.beginPath()
  ctx.moveTo(x, y)
  // The edge of the light is brushed, so it wanders a little on its way out.
  const edge = (at: number, r: number, k: number) => {
    const a = at * turn + angle - Math.PI / 2 + (k % 2 ? 0.05 : -0.03) * Math.min(1, share * 6)
    ctx.lineTo(x + r * Math.cos(a), y + r * Math.sin(a))
  }
  for (let k = 1; k <= 7; k++) edge(0, k * 45, k)
  for (let k = 0; k <= 24; k++) edge((share * k) / 24, 340, 0)
  for (let k = 7; k > 0; k--) edge(share, k * 45, k)
  ctx.closePath()
  ctx.clip()
  put('planet-day', x, y, { scale, angle })
  ctx.restore()

  let from = 0
  let sport: Sport | undefined
  for (const item of sports) {
    from += day[item] / 86_400
    if (!sport && now < from) sport = item
  }
  const bump = 2.2 * Math.abs(Math.sin(phase * 18 * Math.PI))
  const ground = y - radius - 3
  // Each figure is placed by the middle of its frame, so these lift the feet onto the road.
  if (sport === 'bike') put('rider-bike', x, ground - 58 - bump, { scale: 0.92 })
  else if (sport === 'run') {
    const step = Math.floor(phase * 60) % 4
    put(`rider-run-${(step === 3 ? 1 : step) as 0 | 1 | 2}`, x, ground - 60 - 2 * bump, {
      scale: 0.92,
    })
  } else if (sport === 'swim') put('rider-swim', x, ground - 12 - bump, { scale: 0.92 })
  else put('rider-rest', x, ground - 26, { scale: 0.92 })
  ctx.restore()
  annotate(ctx, 'one turn is 24 hours', mono)
}

// A week of rowhouses. Storeys are hours, painted by sport, and the lights come on in turn.
const storeys = 8
const storeyHeight = 40.3

export function street(
  ctx: Pen,
  { week }: Extract<WrappedStory, { id: 'week' }>,
  phase: number,
  mono: string,
) {
  const put = stage(ctx, 'week', atlases.week)
  if (!put) return
  const top = 316
  put('scene', 0, top)
  const longest = Math.max(...week.map(day => day.seconds))
  const unit = longest / storeys
  for (const [i, day] of week.entries()) {
    const [x, ground] = plots[i]
    const y = ground + top
    const total = day.seconds ? Math.max(1, Math.round(day.seconds / unit)) : 0
    // Whole storeys go to the largest remainders, so the house still adds up.
    const shares = sports.map(sport => ({
      sport,
      exact: (day[sport] / (day.seconds || 1)) * total,
    }))
    const floors = { swim: 0, bike: 0, run: 0 }
    for (const { sport, exact } of shares) floors[sport] = Math.floor(exact)
    const spare = total - sports.reduce((n, sport) => n + floors[sport], 0)
    shares.sort((a, b) => (b.exact % 1) - (a.exact % 1))
    for (const { sport } of shares.slice(0, spare)) floors[sport]++
    const built = sports.flatMap(sport => Array.from({ length: floors[sport] }, () => sport))
    for (const [level, sport] of built.entries()) {
      const middle = y - (level + 0.5) * storeyHeight
      if (level === 0) put(`door-${sport}`, x, middle)
      else {
        const lit = Math.sin(phase * turn + i * 2.3 + level * 4.1) > 0.1 ? 1 : 0
        put(`floor-${sport}-${lit}`, x, middle)
      }
    }
    if (total) {
      const eaves = y - total * storeyHeight
      put(`roof-${(i % 3) as 0 | 1 | 2}`, x, eaves - 30.5)
      if (day.seconds === longest)
        for (let k = 0; k < 4; k++) {
          const t = (phase * 2 + k / 4) % 1
          ctx.beginPath()
          const r = 5 + 15 * t
          ctx.ellipse(
            x + 40 + 34 * t + 5 * Math.sin(t * 7 + k),
            eaves - 86 - 62 * t,
            r * 1.25,
            r,
            0,
            0,
            turn,
          )
          ctx.fillStyle = `rgba(214,222,236,${0.85 * (1 - t)})`
          ctx.fill()
        }
    }
    ctx.font = '29px ' + mono
    ctx.textAlign = 'center'
    ctx.fillStyle = pencil
    ctx.fillText(day.name.slice(0, 3), x - 8, y + 66)
  }
  const minutes = Math.round(unit / 60)
  const floor =
    minutes < 60
      ? `${minutes} min`
      : `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, '0')}m`
  const crowded = week.findIndex(day => day.seconds === longest) < 3
  annotate(ctx, `one floor is ${floor}`, mono, crowded ? 1032 : 330, 92)
}
