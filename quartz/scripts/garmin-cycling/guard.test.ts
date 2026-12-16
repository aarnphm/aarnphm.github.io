import assert from 'node:assert/strict'
import { mkdtemp, readdir, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test, { type TestContext } from 'node:test'
import type { RawStravaActivity } from '../../plugins/stores/strava'
import {
  emptyActivityBridgeLedger,
  type ActivityBridgeWahooActivity,
} from '../../plugins/stores/activity-bridge'
import { sendRecording } from './attempts'
import { planCycling } from './plan'
import { recoverSharing, withActivitiesPaused } from './sharing'

const start = '2026-10-05T16:00:00Z'
const ride: RawStravaActivity = {
  id: '9007199254740995',
  name: 'Morning',
  sportType: 'VirtualRide',
  startDate: start,
  startDateLocal: start,
  elapsedTime: 3600,
  movingTime: 3600,
  distance: 27000,
  totalElevationGain: 60,
  averageSpeed: 7.5,
}
const fit: ActivityBridgeWahooActivity = {
  id: 'wahoo:1',
  workoutId: 1,
  sport: 'bike',
  name: 'Trainer',
  startDate: '2026-10-05T16:02:00Z',
  startDateLocal: start,
  distanceM: 19500,
  movingTimeS: 3300,
  elapsedTimeS: 3300,
  fitUrl: 'https://example.org/1.fit',
  fitSha256: 'a'.repeat(64),
}
test('one transfer for a dual recording, plus independent Wahoo-only and Strava-only rides', () => {
  const next = { ...ride, id: '22', startDate: '2026-10-05T17:00:00Z', sportType: 'Ride' }
  const other = { ...fit, id: 'wahoo:2', workoutId: 2, startDate: '2026-10-05T18:01:00Z' }
  const sources = [
    ride,
    next,
    { ...ride, id: '31', sportType: 'Run', startDate: '2026-10-06T16:00:00Z' },
  ]
  const plans = planCycling([fit, other], sources, [], emptyActivityBridgeLedger())
  assert.deepEqual(
    plans.map(p => [p.wahoo?.id, p.strava?.id]),
    [
      [fit.id, ride.id],
      [undefined, next.id],
      [other.id, undefined],
    ],
  )
  const live = [
    { sport: 'bike', startDate: '2026-10-05T16:15:00Z', elapsedTimeS: 2600 },
    { sport: 'run', startDate: next.startDate, elapsedTimeS: 3600 },
  ]
  assert.deepEqual(
    planCycling([fit], sources, live, emptyActivityBridgeLedger()).map(p => p.strava?.id),
    [next.id],
  )
})
test('a single split Garmin recording covers the corresponding longer source, adjacent rides stay separate', () => {
  const live = [{ sport: 'bike', startDate: '2026-10-05T16:45:00Z', elapsedTimeS: 900 }]
  const rides = [
    ride,
    { ...ride, id: '44', startDate: '2026-10-05T17:00:00Z', elapsedTime: 100 },
    { ...ride, id: '45', startDate: '2026-10-05T17:01:41Z', elapsedTime: 100 },
  ]
  assert.deepEqual(
    planCycling([], rides, live, emptyActivityBridgeLedger()).map(p => p.strava?.id),
    ['44', '45'],
  )
})

// Replay the two provider representations at the HTTP boundary. Failure modes: stale permission
// readback, an ambiguous connection, interrupted uploads, failed restore, and an already-off switch.
const session = { headers: {} }
const other = ['HEALTH_EXPORT', 'HISTORICAL_DATA_EXPORT', 'WORKOUT_IMPORT', 'MCT_EXPORT']
const enabled = [...other, 'ACTIVITY_EXPORT']
async function providers(t: TestContext) {
  const dir = await mkdtemp(join(tmpdir(), 'cycling-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  const state = {
    permissions: enabled.slice(),
    stale: false,
    duplicate: false,
    rejectRestore: false,
    changes: 0,
    uploads: 0,
    pending: true,
  }
  const cookie = process.env.TRAININGPEAKS_AUTH_COOKIE
  process.env.TRAININGPEAKS_AUTH_COOKIE = 'fixture'
  t.after(() => {
    if (cookie === undefined) delete process.env.TRAININGPEAKS_AUTH_COOKIE
    else process.env.TRAININGPEAKS_AUTH_COOKIE = cookie
  })
  t.mock.method(globalThis, 'fetch', async (url: string, init?: RequestInit) => {
    const { pathname } = new URL(url)
    if (pathname === '/upload-service/upload' && init?.method === 'POST') {
      state.uploads++
      return new Response(null, {
        status: 202,
        headers: { Location: '/upload-service/status/123', 'Location-In-Milliseconds': '1' },
      })
    }
    if (pathname === '/upload-service/status/123') {
      if (state.pending) return new Response(null, { status: 404 })
      return Response.json({
        detailedImportResult: { successes: [{ internalId: 456 }], failures: [] },
      })
    }
    const partner = { applicationName: 'TrainingPeaks', consumerKey: 'tp', userProfilePk: 123 }
    if (pathname === '/partner-service/user-partner-connection')
      return Response.json(state.duplicate ? [partner, partner] : [partner])
    if (pathname === '/partner-service/consumer/permissions')
      return Response.json([{ consumerKey: 'tp', permissions: state.permissions }])
    if (pathname === '/partner-service/consumer/permissions/tp' && init?.method === 'PUT') {
      const { permissions } = JSON.parse(String(init.body))
      if (state.rejectRestore && permissions.includes('ACTIVITY_EXPORT'))
        return new Response(null, { status: 503 })
      state.permissions = permissions
      state.changes++
      return new Response(null, { status: 204 })
    }
    if (pathname === '/account/manage-applications') {
      const label =
        (state.stale || state.permissions.includes('ACTIVITY_EXPORT') ? 'Activities/' : '') +
        "Workouts/Health/Women's Health"
      return new Response(
        `<table><tr><td><div>Garmin</div><div>Permission: ${label}</div></td><td>${label}</td><td>Remove Permission</td></tr></table>`,
        { headers: { 'Content-Type': 'text/html' } },
      )
    }
    throw new Error('unexpected provider operation')
  })
  return { dir, state }
}

test('upload failure restores the exact initial permission set and clears recovery state', async t => {
  const { dir, state } = await providers(t)
  await assert.rejects(
    withActivitiesPaused(session, dir, async check => {
      await check()
      assert.deepEqual(state.permissions, other)
      throw new Error('import rejected')
    }),
    /import rejected/,
  )
  assert.deepEqual(state.permissions.toSorted(), enabled.toSorted())
  assert.deepEqual(await readdir(dir), [])
})
test('an existing pause stays off, and ambiguous permissions never permit a transfer', async t => {
  const { dir, state } = await providers(t)
  state.permissions = other.slice()
  let writes = 0
  const upload = async () => {
    writes++
  }
  await withActivitiesPaused(session, dir, upload)
  state.stale = true
  await assert.rejects(withActivitiesPaused(session, dir, upload))
  state.duplicate = true
  await assert.rejects(withActivitiesPaused(session, dir, upload))
  assert.equal(writes, 1)
  assert.equal(state.changes, 0)
})
test('an unconfirmed pause blocks the batch, even when Garmin accepted the update', async t => {
  const { dir, state } = await providers(t)
  state.stale = true
  let writes = 0
  await assert.rejects(
    withActivitiesPaused(session, dir, async () => {
      writes++
    }),
  )
  assert.equal(writes, 0)
  assert.deepEqual(state.permissions.toSorted(), enabled.toSorted())
})
test('a failed restore is recoverable on the next run even without new rides', async t => {
  const { dir, state } = await providers(t)
  state.rejectRestore = true
  await assert.rejects(withActivitiesPaused(session, dir, async () => {}))
  assert.deepEqual(state.permissions, other)
  state.rejectRestore = false
  await recoverSharing(session, dir)
  assert.deepEqual(state.permissions.toSorted(), enabled.toSorted())
  assert.deepEqual(await readdir(dir), [])
})

// The status can remain unavailable after acceptance. A second invocation must settle
// the original job before restoring sharing, without uploading the file a second time.
test('unresolved Garmin acceptance holds the pause across recovery attempts', async t => {
  const { dir, state } = await providers(t)
  await assert.rejects(
    withActivitiesPaused(session, dir, async check => {
      await check()
      await sendRecording(session, dir, {
        strava: ride,
        startDate: start,
        elapsedTimeS: 3600,
        distanceM: 27000,
        title: ride.name,
        filename: 'strava-9007199254740995.tcx',
        bytes: Buffer.from('recording'),
        sha256: 'a'.repeat(64),
      })
    }),
  )
  assert.deepEqual(state.permissions, other)
  await assert.rejects(recoverSharing(session, dir))
  assert.deepEqual(state.permissions, other)
  state.pending = false
  await recoverSharing(session, dir)
  assert.deepEqual(state.permissions.toSorted(), enabled.toSorted())
  assert.equal(state.uploads, 1)
  assert.deepEqual(await readdir(dir), ['strava-9007199254740995.tcx.json'])
})
