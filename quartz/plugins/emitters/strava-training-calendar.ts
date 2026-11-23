import { readFile } from 'node:fs/promises'
import { parseEnv } from 'node:util'
import type { LoadedStravaData } from '../../util/strava-payload'
import type { TrainingPeaksCalendar } from '../../util/trainingpeaks-calendar'
import { sealTrainingCalendar } from '../../util/training-calendar-crypto'
import { linkTrainingPeaksCalendarActivities } from '../../util/trainingpeaks-activity-links'
import { trainingPeaksActivityPeaks } from '../../util/trainingpeaks-calendar-peaks'
import { trainingPeaksLocalZones } from '../../util/trainingpeaks-calendar-zones'
import { trainingPeaksHasPlan } from '../../util/trainingpeaks-execution'
import { isRecord } from '../../util/type-guards'

type StravaActivity = NonNullable<LoadedStravaData['trackedCache']>['activities'][string]

export async function serializeTrainingCalendar(calendar: TrainingPeaksCalendar | null) {
  let key = process.env.TRAINING_CALENDAR_DATA_KEY
  if (key === undefined) {
    try {
      key = parseEnv(await readFile('.env', 'utf8')).TRAINING_CALENDAR_DATA_KEY
    } catch (error) {
      if (!isRecord(error) || error.code !== 'ENOENT') throw error
    }
  }
  return sealTrainingCalendar(calendar, key)
}

/**
 * Links the imported TrainingPeaks calendar to the recorded activities. The calendar is sealed
 * before it is written; `plannedActivityIds` names only the activities that have a planned
 * workout, so pages can render the planned tab before the calendar is unlocked.
 */
export function linkTrainingCalendar(
  imported: TrainingPeaksCalendar | null,
  activities: readonly StravaActivity[],
  { payload, analytics, sources, wahooActivities }: LoadedStravaData,
) {
  if (!imported) return { calendar: null, plannedActivityIds: [] }
  const linked = linkTrainingPeaksCalendarActivities(
    imported,
    activities.flatMap(activity => {
      const detail = payload.details[String(activity.id)]
      return detail
        ? [
            {
              ...activity,
              sport: detail.sport,
              garmin: detail.garmin,
              wahoo: detail.wahoo ? wahooActivities[detail.wahoo.activityId] : undefined,
              peaks: trainingPeaksActivityPeaks({
                strava: sources.strava?.streams?.[String(activity.id)],
                garmin: detail.garmin
                  ? sources.garmin?.streams?.[detail.garmin.activityId]
                  : undefined,
                powerCurve: detail.powerCurve,
              }),
            },
          ]
        : []
    }),
  )
  return {
    calendar: { ...linked, localZones: trainingPeaksLocalZones(analytics, payload.zones.ftp) },
    plannedActivityIds: linked.workouts.flatMap(workout =>
      workout.activity && trainingPeaksHasPlan(workout) ? [workout.activity.id] : [],
    ),
  }
}
