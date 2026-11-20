import assert from 'node:assert/strict'
import test from 'node:test'
import {
  gustArrival,
  gustWeight,
  gusts,
  loopAlong,
  loopUp,
  windAcross,
  windAt,
  windTables,
} from './wind-field'

const periods = [6, 6.27, 7.5, 9]
const lanes = [0.05, 0.25, 0.5, 0.75, 0.95]

// Every tenth of a second of one loop at a point.
const series = (table: 'gust' | 'breeze', period: number, across: number, travel = 0) => {
  const tables = windTables(period)
  const out: number[] = []
  for (let now = 0; now < tables.loop; now += 0.1)
    out.push(windAt(tables[table], tables.loop, now, across, travel))
  return out
}
// Gusts that pass a point: runs of the gust series above one half.
const hits = (values: number[]) =>
  values.filter((value, index) => value > 0.5 && values[(index || values.length) - 1] <= 0.5).length

test('the air is still for a third of every loop at every place', () => {
  for (const period of periods)
    for (const across of lanes) {
      const breeze = series('breeze', period, across)
      const gust = series('gust', period, across)
      const still = breeze.filter(value => value === 0).length / breeze.length
      assert(still > 0.33, `period ${period}, across ${across}: ${still}`)
      breeze.forEach((value, index) => value === 0 && assert(gust[index] < 0.02))
    }
})

test('the front crosses every lane and a patch keeps to its own', () => {
  const fronts = gusts.filter(gust => !gust.half)
  const patches = gusts.filter(gust => gust.half)
  assert(fronts.length >= 1 && patches.length >= 3)
  for (const across of lanes)
    for (const front of fronts) assert.equal(gustWeight(front, across), front.strength)
  for (const patch of patches) {
    assert.equal(gustWeight(patch, patch.centre), patch.strength)
    assert.equal(gustWeight(patch, patch.centre + patch.half * 1.5), 0)
    assert.equal(gustWeight(patch, patch.centre - patch.half * 1.5), 0)
  }
})

test('two places side by side across the wind are hit a different number of times', () => {
  for (const period of periods) {
    const counts = lanes.map(across => hits(series('gust', period, across)))
    assert(Math.min(...counts) >= 2, `${counts}`)
    assert(new Set(counts).size > 1, `period ${period}: ${counts}`)
    const low = series('gust', period, 0.23)
    const high = series('gust', period, 0.7)
    assert(low.some((value, index) => value > 0.5 && high[index] < 0.15))
    assert(high.some((value, index) => value > 0.5 && low[index] < 0.15))
  }
})

test('a gust reaches a point further downwind later, a slow gust later still', () => {
  const { loop } = windTables(7.5)
  for (const gust of gusts) {
    assert(gustArrival(gust, loop, 4) > gustArrival(gust, loop, 1))
    const spread = gustArrival(gust, loop, 2) - gustArrival(gust, loop, 0)
    assert(Math.abs(spread - 2 / gust.pace) < 1e-9)
  }
})

test('a crown leans with a gust, swings back past rest and is at rest before the loop ends', () => {
  for (const period of periods)
    for (const shape of ['broadleaf', 'conifer'] as const) {
      const { lean, loop } = windTables(period)
      const table = lean[shape]
      let peak = 0
      let trough = 0
      let at = 0
      for (let index = 0; index < table.length; index++) {
        if (table[index] > peak) {
          peak = table[index]
          at = (index / table.length) * loop
        }
        trough = Math.min(trough, table[index])
      }
      assert(Math.abs(peak - 1) < 1e-6)
      assert(at > 0 && at < 1.6, `${shape} ${period}: peak ${at} s after the gust`)
      assert(trough < -0.08, `${shape} ${period}: ${trough}`)
      assert(Math.abs(table[Math.floor(table.length * 0.9)]) < 0.02)
    }
  const { lean } = windTables(6.27)
  const trough = (table: Float32Array) => Math.min(...table)
  assert(trough(lean.conifer) < trough(lean.broadleaf))
})

test('the ground below the mountains spans the lanes for any wind direction', () => {
  for (const [dx, dy] of [
    [1, 0],
    [-1, 0],
    [0.8, 0.6],
    [0.6, -0.8],
  ]) {
    const corners = [
      windAcross(0, 768 * 0.4, dx, dy, 1024, 768),
      windAcross(1024, 768 * 0.4, dx, dy, 1024, 768),
      windAcross(0, 768, dx, dy, 1024, 768),
      windAcross(1024, 768, dx, dy, 1024, 768),
    ]
    assert.equal(Math.min(...corners), 0)
    assert.equal(Math.max(...corners), 1)
    assert.equal(windAcross(500, 10, dx, dy, 1024, 768) >= 0, true)
  }
})

test('a clump leaves rest only when the air moves', () => {
  for (let angle = 0; angle < Math.PI * 2; angle += 0.1) {
    assert.equal(loopAlong(angle, 0, 0), 0)
    assert.equal(loopUp(angle, 0, 0), 0)
    assert(loopAlong(angle, 1, 1) >= 0 && loopAlong(angle, 1, 1) <= 2.2 + 1e-9)
    assert(loopUp(angle, 1, 1) >= 0 && loopUp(angle, 1, 1) <= 1.25 + 1e-9)
  }
  assert.equal(loopAlong(0, 1, 1), 0)
  assert(loopUp(Math.PI / 2, 1, 1) > 1)
})
