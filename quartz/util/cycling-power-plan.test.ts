import assert from 'node:assert/strict'
import test from 'node:test'
import { cyclingElapsedAt, solveCyclingPlan } from './cycling-power-plan'

const flat = { distanceM: 4000, profile: [50, 50, 50], aidM: [], laps: null }
const setup = { massKg: 80, cda: 0.3, crr: 0.004, hillPct: 0 }
const close = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-5, a + ' ≠ ' + b)

test('4 km at 10 m/s: crank power balances drag and rolling loss', () => {
  const watts = (183.75 + 31.392) / 0.97
  const forward = solveCyclingPlan(flat, { ...setup, watts })
  const inverse = solveCyclingPlan(flat, { ...setup, timeS: 400 })
  assert.ok(forward && inverse)
  close(forward.timeS, 400)
  close(inverse.watts, watts)
  assert.deepEqual(
    forward.splits.map(s => s.endM),
    [1000, 2000, 3000, 4000],
  )
})

test('terrain pacing preserves time-weighted power, aid splits divide intervals', () => {
  const course = { ...flat, profile: [0, 80, 0], aidM: [500, 3500] }
  const setupHill = { ...setup, hillPct: 20 }
  const p = solveCyclingPlan(course, { ...setupHill, watts: 230 })
  assert.ok(p)
  const [up, down] = p.segments
  close(up.watts / down.watts, 1.5)
  assert.ok(up.timeS > down.timeS)
  close(up.grade, 0.04)
  assert.deepEqual(
    p.splits.map(s => s.endM),
    [500, 3500, 4000],
  )
  close(p.splits[0].timeS, up.timeS / 4)
  close(p.splits[1].elapsedS, up.timeS + down.timeS * 0.75)
  for (const rows of [p.segments, p.splits]) {
    close(rows.reduce((a, s) => a + s.watts * s.timeS, 0) / p.timeS, 230)
    close(rows.at(-1)!.elapsedS, p.timeS)
  }
  const inverse = solveCyclingPlan(course, { ...setupHill, timeS: p.timeS })
  assert.ok(inverse)
  close(inverse.watts, 230)
})

test('multi-lap distance already covers the whole route; unreachable splits have no result', () => {
  const course = { ...flat, laps: 2 }
  assert.deepEqual(
    solveCyclingPlan(course, { ...setup, watts: 180 })?.splits.map(s => s.endM),
    [2000, 4000],
  )
  for (const profile of [[], [1], [0, NaN]])
    assert.equal(solveCyclingPlan({ ...flat, profile }, { ...setup, watts: 180 }), null)
  assert.equal(solveCyclingPlan({ ...flat, profile: [400, 0] }, { ...setup, timeS: 86400 }), null)
  assert.equal(solveCyclingPlan(flat, { ...setup, timeS: 0.1 }), null)
  assert.equal(solveCyclingPlan(flat, { ...setup, hillPct: 31, watts: 180 }), null)
})

test('signed relative airspeed, efficiency and air density balance at 10 m/s', () => {
  for (const [headwindKph, airWatts] of [
    [18, 337.5],
    [-54, -37.5],
  ]) {
    const args = { ...setup, crr: 0.02, headwindKph, airDensity: 1, efficiencyPct: 80 }
    const watts = (156.96 + airWatts) / 0.8
    close(solveCyclingPlan(flat, { ...args, watts })!.timeS, 400)
    close(solveCyclingPlan(flat, { ...args, timeS: 400 })!.watts, watts)
  }
})

test('only intermediate checkpoints include a stop, even inside a sample', () => {
  const course = { ...flat, aidM: [500, 3500] }
  const watts = (183.75 + 31.392) / 0.97
  const plan = solveCyclingPlan(course, { ...setup, watts, stopSeconds: 60 })!
  close(plan.timeS, 520)
  close(plan.movingTimeS, 400)
  for (const [d, t] of [
    [0, 0],
    [499, 49.9],
    [500, 110],
    [600, 120],
    [3500, 470],
    [4000, 520],
  ])
    close(cyclingElapsedAt(plan, d), t)
  close(plan.splits[1].timeS, 360)
  close(plan.splits[1].elapsedS, 470)
  close(solveCyclingPlan(course, { ...setup, timeS: 520, stopSeconds: 60 })!.watts, watts)
  assert.equal(solveCyclingPlan(course, { ...setup, timeS: 120, stopSeconds: 60 }), null)
})

test('grade threshold scales the effort and invalid assumptions reject the plan', () => {
  const hill = { ...flat, profile: [0, 80, 0] }
  const plan = solveCyclingPlan(hill, { ...setup, watts: 200, hillPct: 20, fullGradePct: 8 })!
  close(plan.segments[0].watts / plan.segments[1].watts, 1.1 / 0.9)
  for (const invalid of [
    { airDensity: 0 },
    { efficiencyPct: 101 },
    { efficiencyPct: 0 },
    { headwindKph: NaN },
    { stopSeconds: -1 },
    { fullGradePct: 0 },
  ])
    assert.equal(solveCyclingPlan(flat, { ...setup, watts: 200, ...invalid }), null)
})
