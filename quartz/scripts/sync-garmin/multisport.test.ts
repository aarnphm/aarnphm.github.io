import { toHtml } from 'hast-util-to-html'
import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import test, { type TestContext } from 'node:test'
import type { RawStravaActivity } from '../../plugins/stores/strava'
import { triathlonCardFactory } from '../../components/triathlon-day-card'
import { matchGarminActivity, type GarminCache } from '../../plugins/stores/garmin'
import { serializeStravaDetails } from '../../util/strava-detail'
import { buildStravaData } from '../../util/strava-payload'
import { buildDayCard } from '../../util/triathlon-card'
import { triathlonDateTree } from '../../util/triathlon-date-route'
import { isTriathlonDailyAnalytics } from '../../util/triathlon-day-analytics'
import { syncGarminActivities } from './activities'

const date = '2026-06-14'
const at = (offset: number) =>
  new Date(Date.parse(date + 'T12:00:00Z') + 1000 * offset).toISOString()
const splits = [
  { typeKey: 'lap_swimming', start: 0, elapsedDuration: 900, distance: 750 },
  { typeKey: 'transition_v2', start: 900, elapsedDuration: 120, distance: 110 },
  { typeKey: 'indoor_cycling', start: 1020, elapsedDuration: 3600, distance: 0 },
  { typeKey: 'transition_v2', start: 4620, elapsedDuration: 80, distance: 60 },
  { typeKey: 'running', start: 4700, elapsedDuration: 1500, distance: 5000 },
]

async function connect(t: TestContext) {
  const parent = {
    activityId: 100,
    activityName: 'Sunday',
    isParent: true,
    activityType: { typeKey: 'multi_sport' },
    startTimeGMT: at(0),
    elapsedDuration: 6200,
    activityTrainingLoad: 321,
  }
  const failed = new Set<number>()
  const server = createServer((req, res) => {
    res.setHeader('Content-Type', 'application/json')
    const path = req.url?.split('?')[0]
    if (path === '/activitylist-service/activities/search/activities') {
      res.end(JSON.stringify([parent]))
      return
    }
    const id = Number(path?.split('/').at(-1))
    if (failed.has(id)) {
      res.writeHead(503).end('{}')
      return
    }
    if (id === 100) {
      res.end(
        JSON.stringify({
          activityId: id,
          isMultiSportParent: true,
          activityTypeDTO: parent.activityType,
          metadataDTO: {
            childIds: [101, 102, 103, 104, 105],
            childActivityTypes: splits.map(split => split.typeKey),
          },
        }),
      )
      return
    }
    const split = splits[id - 101]
    if (!split) {
      res.writeHead(404).end('{}')
      return
    }
    res.end(
      JSON.stringify({
        activityId: id,
        parentId: 100,
        activityTypeDTO: { typeKey: split.typeKey },
        summaryDTO: {
          startTimeGMT: at(split.start),
          distance: split.distance,
          elapsedDuration: split.elapsedDuration,
          activityTrainingLoad: (id - 100) * 60,
        },
      }),
    )
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  t.after(() => new Promise<void>(resolve => server.close(() => resolve())))
  const address = server.address()
  assert.ok(address && typeof address !== 'string')
  const base = 'http://127.0.0.1:' + address.port
  const refresh = async (cached?: GarminCache): Promise<GarminCache> => {
    const previous = cached ?? {
      activities: {},
      lastSync: Date.parse(at(7200)),
      fitTrainingEffects: { 'connect:100': { aerobic: null, anaerobic: null } },
    }
    const result = await syncGarminActivities(
      { headers: {} },
      base,
      previous,
      date,
      date,
      100,
      0,
      false,
      0,
    )
    return { ...previous, activities: result.sorted }
  }
  return { failed, refresh }
}

function recording(
  id: string,
  sportType: string,
  start: number,
  elapsedTime: number,
  distance: number,
): RawStravaActivity {
  return {
    id,
    sportType,
    name: 'Sunday',
    distance,
    elapsedTime,
    movingTime: elapsedTime,
    totalElevationGain: 0,
    startDate: at(start),
    startDateLocal: at(start),
    averageSpeed: distance / elapsedTime,
  }
}

const activities = [
  recording('1', 'Swim', 0, 900, 750),
  recording('2', 'Workout', 900, 119, 110),
  recording('3', 'VirtualRide', 900, 3720, 32000),
  recording('4', 'Workout', 4620, 71, 58),
  recording('5', 'Run', 4700, 1500, 5000),
]

function project(garmin: GarminCache, rows: RawStravaActivity[]) {
  return buildStravaData(
    {
      garmin,
      strava: {
        athleteId: '10',
        auth: { refreshToken: '', obtainedAt: 0 },
        lastActivityStart: garmin.lastSync,
        lastSync: garmin.lastSync,
        activities: Object.fromEntries(rows.map(row => [row.id, row])),
      },
      apple: null,
      core: null,
      oura: null,
      wahoo: null,
      weather: null,
    },
    date,
    null,
    {},
    'unused-fixture-directory',
  )
}

test('Connect parent groups existing recordings in watch order without adding load or strength sessions', async t => {
  const { refresh } = await connect(t)
  const garmin = await refresh()
  const { payload, analytics } = project(garmin, activities)
  assert.deepEqual(
    payload.days[0].items.map(item => item.sport),
    ['swim', 'bike', 'run'],
  )
  assert.equal(payload.totalCount, 3)
  assert.equal(payload.totalTimeS, 6120)
  assert.equal(payload.strengthTotal.count, 0)
  assert.equal(payload.details['3'].distanceKm, 32)
  assert.deepEqual(analytics.activities.map(row => row.id).sort(), ['1', '3', '5'])
  assert.deepEqual(Object.keys(garmin.activities), ['connect:100'])
  assert.equal(matchGarminActivity(recording('9', 'Run', 0, 6200, 0), 'run', garmin), null)
  const summary = payload.dailyAnalytics[date]
  assert.notEqual(summary.training?.exerciseLoadSource, 'garmin')
  assert.equal(summary.multisport?.length, 1)
  const session = summary.multisport[0]
  assert.equal(session.id, 'connect:100')
  assert.equal(session.source, 'garmin')
  assert.deepEqual(
    session.legs.map(leg => leg.stravaId),
    ['1', '2', '3', '4', '5'],
  )
  assert.equal(session.legs[2].distanceM, null)
  assert.deepEqual(
    session.legs.map(leg => leg.elapsedTimeS),
    [900, 120, 3600, 80, 1500],
  )
  const manifest = JSON.parse(serializeStravaDetails(payload).manifest)
  assert.ok(isTriathlonDailyAnalytics(manifest.dailyAnalytics))
  assert.deepEqual(manifest.dailyAnalytics[date].multisport, summary.multisport)
  const log = triathlonDateTree({ [date]: payload.days[0] })[0].months[0].days[0]
  assert.equal(log.count, 3)
  assert.ok(log.sports.includes('multisport'))
  for (const extras of [{}, { embedded: true, analytics: true }]) {
    const html = toHtml(buildDayCard(triathlonCardFactory, date, payload, extras))
    assert.match(html, /connect.garmin.com\/modern\/activity\/100"/)
    for (const id of ['2', '4']) {
      const link = html.match(new RegExp('<a [^>]*id="tri-activity-' + id + '"[^>]*>'))?.[0]
      assert.ok(link)
      assert.ok(link.includes('href="https://www.strava.com/activities/' + id + '"'), link)
      assert.match(link, /title="T[12] · Strava"/)
    }
    assert.match(html, /1:43:20/)
    assert.match(
      html,
      /swim[\s\S]*15:00[\s\S]*T1[\s\S]*2:00[\s\S]*bike[\s\S]*1:00:00[\s\S]*T2[\s\S]*1:20[\s\S]*run[\s\S]*25:00/,
    )
    assert.deepEqual(
      [...html.matchAll(/<section[^>]*data-activity-id="(\d+)"[^>]*data-sport=/g)].map(
        match => match[1],
      ),
      ['1', '3', '5'],
    )
  }
  const scoped = toHtml(buildDayCard(triathlonCardFactory, date, payload, { sport: 'run' }))
  assert.doesNotMatch(scoped, /multisport/)
})

test('Strava races color only the matched multisport session and keep native tag provenance', async t => {
  const { refresh } = await connect(t)
  const rows = [
    ...activities.slice(0, 4),
    { ...activities[4], tags: [], workoutType: 1 },
    { ...recording('6', 'Walk', 8000, 600, 500), tags: ['Recovery'] },
  ]
  const { payload, analytics } = project(await refresh(), rows)
  const day = payload.days[0]
  const session = payload.dailyAnalytics[date].multisport?.[0]
  assert.equal(session?.race, true)
  assert.equal(session.legs.length, 5)
  assert.deepEqual(triathlonDateTree({ [date]: day })[0].months[0].days[0].raceSports, [
    'multisport',
    'swim',
    'bike',
    'run',
  ])
  for (const list of [day.items, Object.values(payload.details), analytics.activities]) {
    assert.deepEqual(Object.fromEntries(list.map(a => [a.id, a.raceSource])), {
      '1': 'multisport',
      '3': 'multisport',
      '5': 'strava',
      '6': undefined,
    })
  }
  assert.equal(analytics.events.length, 0)
  const manifest = JSON.parse(serializeStravaDetails(payload).manifest)
  assert.ok(isTriathlonDailyAnalytics(manifest.dailyAnalytics))
  assert.equal(manifest.dailyAnalytics[date].multisport[0].race, true)
  const html = toHtml(buildDayCard(triathlonCardFactory, date, payload))
  assert.equal(html.match(/data-activity-tag="race"/g)?.length, 3)
  assert.doesNotMatch(html, /data-activity-id="6"[^>]*data-race-source=/)
})

test('explicit Race and sport-specific workout types work without Garmin or date-wide inference', () => {
  const rows = [
    { ...recording('1', 'Swim', 0, 900, 750), tags: ['Race'] },
    { ...recording('2', 'Ride', 1200, 900, 5000), workoutType: 11 },
    { ...recording('3', 'Run', 2400, 900, 3100), name: '#race', workoutType: 3 },
    { ...recording('4', 'Ride', 3600, 900, 5100), tags: ['Competition'], workoutType: 1 },
    { ...recording('5', 'Run', 4800, 900, 3000), workoutType: 11 },
  ]
  const { payload } = project({ activities: {}, lastSync: Date.parse(at(7200)) }, rows)
  assert.deepEqual(
    payload.days[0].items
      .filter(a => a.raceSource === 'strava')
      .map(a => a.id)
      .sort(),
    ['1', '2'],
  )
})

test('unavailable splits retain previous data and only unique transition matches leave the activity list', async t => {
  const { failed, refresh } = await connect(t)
  failed.add(102)
  const incomplete = await refresh()
  assert.equal(project(incomplete, activities).payload.details['2'].sport, 'strength')
  failed.clear()
  const complete = await refresh(incomplete)
  failed.add(102)
  const restored = await refresh(complete)
  const other = recording('6', 'Workout', 7200, 900, 0)
  const duplicate = { ...recording('7', 'Workout', 4620, 71, 58), tags: ['Race'] }
  const { payload } = project(restored, [...activities, other, duplicate])
  assert.deepEqual(Object.keys(payload.details).sort(), ['1', '3', '4', '5', '6', '7'])
  assert.equal(payload.dailyAnalytics[date].multisport?.[0].legs[1].elapsedTimeS, 120)
  assert.equal(payload.dailyAnalytics[date].multisport?.[0].legs[3].stravaId, null)
  assert.equal(payload.dailyAnalytics[date].multisport?.[0].race, undefined)
  const ambiguous = toHtml(buildDayCard(triathlonCardFactory, date, payload))
  assert.match(
    ambiguous,
    /connect.garmin.com\/modern\/activity\/104"[^>]*title="T2 · Garmin Connect"/,
  )
  const standalone = project(restored, []).payload
  const html = toHtml(buildDayCard(triathlonCardFactory, date, standalone))
  assert.match(html, /1:43:20/)
  assert.doesNotMatch(html, /tri-pop-rest/)
  assert.equal(standalone.totalCount, 0)
  assert.equal(standalone.days[0].date, date)
})
