import { isActivityKind, type StravaActivityDetail } from '../plugins/stores/strava'
import { isRecord } from './type-guards'

export type TimelineActivity = Pick<
  StravaActivityDetail,
  'sport' | 'electric' | 'raceSource' | 'name' | 'distanceKm' | 'movingTimeS'
>

export function readTimelineActivities(source: string | undefined): TimelineActivity[] {
  if (!source) return []
  const value: unknown = JSON.parse(source)
  if (
    !Array.isArray(value) ||
    !value.every(
      (activity): activity is TimelineActivity =>
        isRecord(activity) &&
        isActivityKind(activity.sport) &&
        (activity.electric === undefined || typeof activity.electric === 'boolean') &&
        (activity.raceSource === undefined ||
          activity.raceSource === 'strava' ||
          activity.raceSource === 'multisport') &&
        typeof activity.name === 'string' &&
        typeof activity.distanceKm === 'number' &&
        Number.isFinite(activity.distanceKm) &&
        activity.distanceKm >= 0 &&
        typeof activity.movingTimeS === 'number' &&
        Number.isFinite(activity.movingTimeS) &&
        activity.movingTimeS >= 0,
    )
  )
    throw new Error('invalid timeline activities')
  return value
}
