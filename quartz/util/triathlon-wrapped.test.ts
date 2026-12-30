import assert from 'node:assert/strict'
import test from 'node:test'
import type { ActivityKind } from '../plugins/stores/strava'
import { rearCogs } from '../components/triathlon/fun/wrapped-drive'
import { wrappedStories } from '../components/triathlon/fun/wrapped-stories'
import { emptyBestEfforts } from './best-efforts'
import { buildHighParkLoops } from './high-park-loops'
import { buildWrapped, wrappedEditions } from './triathlon-wrapped'
import { wrappedPowerSeconds } from './triathlon-wrapped-progress'

const activity = (
  id: string,
  date: string,
  sport: ActivityKind,
  distanceKm: number,
  movingTimeS: number,
) => ({ id, date, sport, distanceKm, movingTimeS, elevationM: 0 })

test('local calendar editions count distinct sessions and sports, even on leap day', () => {
  const entries = [
    activity('1', '2023-12-31', 'bike', 40, 3600),
    activity('2', '2024-01-01', 'run', 5, 1800),
    activity('3', '2024-02-28', 'swim', 1, 1200),
    activity('4', '2024-02-29', 'swim', 1.5, 1800),
    activity('5', '2024-02-29', 'run', 5, 1700),
    activity('6', '2024-02-29', 'bike', 0, 0),
    activity('7', '2024-03-01', 'bike', 20, 2200),
    activity('8', '2024-03-01', 'bike', 5, 300),
    activity('9', '2024-03-02', 'sauna', 0, 3600),
    activity('10', '2025-04-01', 'strength', 0, 7200),
  ]
  const loops = buildHighParkLoops([])
  const years = buildWrapped([...entries, entries[0], entries[2]].reverse(), loops)
  assert.deepEqual(years, buildWrapped(entries, loops))
  assert.deepEqual(
    years.map(year => year.year),
    [2024, 2023],
  )
  const [year] = years
  assert.equal(year.first, '2024-01-01')
  assert.equal(year.last, '2024-03-01')
  assert.equal(year.count, 7)
  assert.equal(year.seconds, 9000)
  assert.equal(year.km, 37.5)
  assert.equal(year.days.length, 4)
  assert.deepEqual(year.days[2], { date: '2024-02-29', swim: 1800, bike: 0, run: 1700 })
  assert.deepEqual(year.streak, { start: '2024-02-28', end: '2024-03-01', count: 3 })
  assert.deepEqual(year.peak, { date: '2024-02-29', seconds: 3500, count: 3 })
  assert.equal(year.mixed, 1)
  assert.equal(year.triple, 1)
  assert.deepEqual(year.sports.run.longest, {
    date: '2024-01-01',
    km: 5,
    href: '/triathlon/on/2024/01/01#tri-activity-2',
  })
  assert.equal(years[1].sports.swim.longest, null)
  assert.deepEqual(buildWrapped([], loops), [])
})

test('park distance and visits come only from matched cycling laps on included rides', () => {
  const entries = [
    activity('1', '2024-09-02', 'bike', 56, 6000),
    activity('2', '2024-09-03', 'bike', 80, 9000),
    activity('3', '2024-09-04', 'run', 10, 3000),
  ]
  const loops = buildHighParkLoops(
    entries.map(entry => ({
      ...entry,
      name: 'ride or run',
      start: entry.date + 'T12:00:00Z',
      route: [],
      analysisRanges: [
        {
          kind: 'segment',
          id: 'a',
          label: 'High Park - Main Loop - Centre Road',
          startElapsedS: 10,
          endElapsedS: 310,
          durationS: 300,
          distanceKm: 1.85,
        },
      ],
    })),
  )
  const [year] = buildWrapped([entries[0], entries[2]], loops)
  assert.deepEqual(year.park, { visits: 1, laps: 1, estimated: 0, km: 1.85 })
})

test('each cog prints the best bike power for its own duration', () => {
  assert.equal(wrappedPowerSeconds.length, rearCogs.length)
  const ride = (id: string, date: string, power: [durationS: number, averageWatts: number][]) => ({
    ...activity(id, date, 'bike', 40, 5400),
    bestEfforts: {
      weightKg: null,
      weightDate: null,
      distance: [],
      climbs: [],
      power: power.map(([durationS, averageWatts]) => ({
        durationS,
        averageWatts,
        startElapsedS: 0,
        endElapsedS: durationS,
        wattsPerKg: null,
        averageHeartRate: null,
        elevationDeltaM: 0,
      })),
    },
  })
  const [year] = wrappedEditions(
    [
      ride('2', '2026-06-10', [
        [5, 900],
        [60, 500],
        [1200, 270],
      ]),
      ride('1', '2026-05-20', [
        [5, 950],
        [60, 420],
        [1200, 230],
      ]),
      { ...ride('3', '2026-06-11', [[1200, 400]]), sport: 'run' as const },
    ],
    buildHighParkLoops([]),
    emptyBestEfforts(),
    [],
    null,
  )
  const card = (cog: number) =>
    wrappedStories(year, false, rearCogs.indexOf(cog)).find(story => story.id === 'power')
  assert.equal(card(11)?.value, '950 W')
  assert.equal(card(11)?.caption, 'Peak five-second power came on May 20.')
  assert.deepEqual(card(11)?.facts, [
    ['1 min', '500 W'],
    ['20 min', '270 W'],
  ])
  assert.equal(card(19)?.value, '270 W')
  assert.equal(card(19)?.headline, 'for 20 minutes.')
  assert.equal(card(19)?.caption, 'Peak 20-minute power came on Jun 10, 40 W above May’s best.')
  assert.deepEqual(card(19)?.facts, [['1 min', '500 W']])
  assert.equal(card(34)?.value, '–')
  assert.equal(card(34)?.headline, 'no two-hour effort.')
})
