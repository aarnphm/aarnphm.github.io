import type { GarminActivity } from '../../plugins/stores/garmin'
import type { Recording } from './recordings'
import { upsertActivityBridgeReceipt } from '../../plugins/stores/activity-bridge'
import { garminConnectActivities, garminConnectActivity } from '../../util/garmin-connect'
import {
  DEFAULT_GARMIN_CONNECT_BASE as base,
  fetchGarminJson,
  type GarminConnectSession,
} from '../../util/garmin-session'
import { updateGarminActivityTitle } from '../../util/garmin-title-update'
import { shiftIsoDay } from '../../util/local-date'
import { TrainingPeaksApi } from '../../util/trainingpeaks-api'
import { isRecord } from '../../util/type-guards'
import {
  readActivityBridgeLedger,
  writeActivityBridgeLedgerAtomic,
} from '../sync-activity-providers'
import { sendRecording } from './attempts'
import { sameRide } from './plan'
import { withActivitiesPaused } from './sharing'

export async function liveActivities(session: GarminConnectSession, day?: string) {
  const seen = new Set<string>()
  const activities: GarminActivity[] = []
  const range = new URLSearchParams({ limit: '100' })
  if (day) {
    range.set('startDate', shiftIsoDay(day, -1))
    range.set('endDate', shiftIsoDay(day, 1))
  }
  for (let offset = 0; ; offset += 100) {
    range.set('start', String(offset))
    const raw = await fetchGarminJson(
      session,
      base,
      '/activitylist-service/activities/search/activities',
      range,
      { signal: AbortSignal.timeout(20000) },
    )
    const page = garminConnectActivities(raw)
    if (!Array.isArray(raw) || raw.length !== page.length)
      throw new Error('Incomplete Garmin activity inventory')
    for (const item of page) {
      const activity = garminConnectActivity(null, item.record, activities.length)
      if (!activity || seen.has(item.id) || !Number.isFinite(Date.parse(activity.startDate)))
        throw new Error('Invalid or shifting Garmin activity inventory; retry')
      seen.add(item.id)
      activities.push(activity)
    }
    if (page.length < 100) return activities
  }
}

async function verifyImport(session: GarminConnectSession, file: Recording, id: string) {
  const raw = await fetchGarminJson(session, base, '/activity-service/activity/' + id, undefined, {
    signal: AbortSignal.timeout(20000),
  })
  const entry =
    isRecord(raw) && garminConnectActivity(raw, { activityType: raw.activityTypeDTO }, 0)
  if (
    !entry ||
    entry.id !== 'connect:' + id ||
    entry.sport !== 'bike' ||
    Math.abs(Date.parse(entry.startDate) - Date.parse(file.startDate)) > 5000 ||
    (file.distanceM != null &&
      Math.abs((entry.distanceM ?? 0) - file.distanceM) > Math.max(30, file.distanceM * 0.01))
  )
    throw new Error(`Garmin cycling readback mismatch: ${id}`)
  return entry
}

async function receipt(file: Recording, id: string) {
  if (!file.wahoo || !file.strava) return
  const now = Date.now()
  const ledger = await readActivityBridgeLedger()
  await writeActivityBridgeLedgerAtomic(
    upsertActivityBridgeReceipt(ledger, {
      direction: 'wahoo-to-garmin',
      sourceProvider: 'wahoo',
      sourceActivityId: file.wahoo.id,
      sourceFitSha256: file.sha256,
      destinationProvider: 'garmin',
      destinationActivityId: 'connect:' + id,
      stravaActivityId: file.strava.id,
      uploadStatus: 'complete',
      uploadToken: null,
      createdAt: now,
      updatedAt: now,
    }),
  )
}

async function calendarCheck(files: Recording[]) {
  const api = new TrainingPeaksApi({ authCookie: process.env.TRAININGPEAKS_AUTH_COOKIE })
  const athlete = await api.athleteId()
  const days = files.map(f => f.startDate.slice(0, 10)).sort()
  const until = shiftIsoDay(days[days.length - 1], 1)
  async function snapshot() {
    const rows: string[] = []
    for (let from = shiftIsoDay(days[0], -1); from <= until; from = shiftIsoDay(from, 90)) {
      const end = shiftIsoDay(from, 89)
      for (const w of await api.workouts(athlete, from, end > until ? until : end))
        rows.push(
          JSON.stringify([
            w.workoutId,
            w.startTime,
            w.totalTime,
            w.distance,
            w.fileId,
            w.lastModifiedDate,
          ]),
        )
    }
    return rows.sort().join('\n')
  }
  const before = await snapshot()
  return async () => {
    if ((await snapshot()) !== before)
      throw new Error(
        'TrainingPeaks workout changes detected during cycling import; inspect the calendar',
      )
    console.log('[cycling] TrainingPeaks workouts unchanged')
  }
}

export async function transfer(
  session: GarminConnectSession,
  dir: string,
  files: Recording[],
  live: GarminActivity[],
  signal: AbortSignal,
) {
  if (!files.length) return
  const ids = new Set(live.map(a => a.id))
  const checkCalendar = await calendarCheck(files)
  signal.throwIfAborted()
  try {
    await withActivitiesPaused(session, dir, async check => {
      for (const file of files) {
        signal.throwIfAborted()
        const latest = await liveActivities(session, file.startDate.slice(0, 10))
        if (latest.some(a => a.sport === 'bike' && sameRide(file, a))) continue
        for (const entry of latest) ids.add(entry.id)
        await check()
        signal.throwIfAborted()
        const id = await sendRecording(session, dir, file)
        if (ids.has('connect:' + id))
          throw new Error('Garmin returned a pre-existing activity; leaving it untouched')
        ids.add('connect:' + id)
        const entry = await verifyImport(session, file, id)
        await receipt(file, id)
        if (entry.name !== file.title) {
          await updateGarminActivityTitle(session, base, id, file.title)
          if ((await verifyImport(session, file, id)).name !== file.title)
            throw new Error(`Garmin title mismatch: ${id}`)
        }
        console.log(`[cycling] verified ${file.filename} → Garmin ${id}`)
      }
    })
  } catch (error) {
    try {
      await checkCalendar()
    } catch (calendarError) {
      console.error(
        '[cycling] Additional TrainingPeaks check failure:',
        calendarError instanceof Error ? calendarError.message : 'unknown',
      )
    }
    throw error
  }
  await checkCalendar()
}
