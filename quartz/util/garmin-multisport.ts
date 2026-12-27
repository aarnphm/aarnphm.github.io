import {
  normalizeGarminSport,
  type GarminCache,
  type GarminMultisportLeg,
} from '../plugins/stores/garmin'
import {
  hasStravaRaceTag,
  isTreatment,
  normalizeKind,
  type RawStravaActivity,
  type StravaRawCache,
} from '../plugins/stores/strava/raw-and-kinds'
import { isRecord } from './type-guards'

export interface GarminMultisportSession {
  source: 'garmin'
  race?: true
  id: string
  startDate: string
  elapsedTimeS: number | null
  distanceM: number | null
  legs: (GarminMultisportLeg & { stravaId: string | null })[]
}

export function multisportKind(typeKey: string) {
  if (typeKey === 'transition' || typeKey.startsWith('transition_')) return 'transition'
  return normalizeGarminSport(typeKey)
}

function matchesLeg(leg: GarminMultisportLeg, recording: RawStravaActivity): boolean {
  if (!leg.startDate || !leg.elapsedTimeS || !(recording.elapsedTime > 0)) return false
  const kind = multisportKind(leg.typeKey)
  if (kind === 'transition') {
    if (
      recording.sportType !== 'Workout' ||
      isTreatment(recording.sportType, recording.name) ||
      (recording.deviceName && !/garmin|forerunner/i.test(recording.deviceName))
    )
      return false
  } else if (!kind || normalizeKind(recording.sportType) !== kind) return false

  const offset = (Date.parse(recording.startDate) - Date.parse(leg.startDate)) / 1000
  const durationDiff = Math.abs(recording.elapsedTime - leg.elapsedTimeS)
  // A virtual course can start before the watch exits T1 and record a different distance.
  if (kind === 'bike' && recording.sportType === 'VirtualRide') {
    const overlap = Math.min(leg.elapsedTimeS, offset + recording.elapsedTime) - Math.max(0, offset)
    return overlap >= 0.95 * Math.max(leg.elapsedTimeS, recording.elapsedTime)
  }
  return (
    Math.abs(offset) <= 2 &&
    durationDiff <= 15 &&
    (leg.distanceM == null ||
      Math.abs(leg.distanceM - recording.distance) <= Math.max(10, leg.distanceM * 0.03))
  )
}

// Match against canonical recordings after duplicate trainer rides have been reconciled.
// The watch parent describes the session; it is never an extra activity or a leg's load.
export function reconcileGarminMultisport(
  strava: StravaRawCache | null,
  garmin: GarminCache | null,
  since?: string,
): { strava: StravaRawCache | null; sessions: Map<string, GarminMultisportSession[]> } {
  const sessions = new Map<string, GarminMultisportSession[]>()
  const recordings = Object.values(strava?.activities ?? {})
  const claims = new Map<string, number>()
  for (const parent of Object.values(garmin?.activities ?? {})) {
    if (!parent.multisport) continue
    const date = parent.startDateLocal.slice(0, 10)
    if (since && date < since) continue
    const day = sessions.get(date) ?? []
    day.push({
      source: 'garmin',
      id: parent.id,
      startDate: parent.startDate,
      elapsedTimeS: parent.elapsedTimeS,
      distanceM: parent.distanceM,
      legs: parent.multisport.map(leg => {
        const candidates = recordings.filter(recording => matchesLeg(leg, recording))
        for (const { id } of candidates) claims.set(id, (claims.get(id) ?? 0) + 1)
        return { ...leg, stravaId: candidates.length === 1 ? candidates[0].id : null }
      }),
    })
    sessions.set(date, day)
  }

  const transitions = new Set<string>()
  for (const day of sessions.values()) {
    day.sort((a, b) => a.startDate.localeCompare(b.startDate))
    for (const session of day)
      for (const leg of session.legs) {
        if (!leg.stravaId) continue
        if (claims.get(leg.stravaId) !== 1) {
          leg.stravaId = null
          continue
        }
        const recording = strava?.activities[leg.stravaId]
        if (recording && hasStravaRaceTag(recording)) session.race = true
        if (multisportKind(leg.typeKey) === 'transition') transitions.add(leg.stravaId)
      }
  }
  if (!strava || !transitions.size) return { strava, sessions }
  const activities = { ...strava.activities }
  for (const id of transitions) delete activities[id]
  return { strava: { ...strava, activities }, sessions }
}

const connectId = (id: unknown) => typeof id === 'string' && /^connect:[1-9]\d*$/.test(id)
const measurement = (n: unknown) =>
  n === null || (typeof n === 'number' && Number.isFinite(n) && n >= 0)

export const isGarminMultisportSession = (value: unknown): value is GarminMultisportSession =>
  isRecord(value) &&
  value.source === 'garmin' &&
  (value.race === undefined || value.race === true) &&
  connectId(value.id) &&
  typeof value.startDate === 'string' &&
  measurement(value.elapsedTimeS) &&
  measurement(value.distanceM) &&
  Array.isArray(value.legs) &&
  value.legs.every(
    leg =>
      isRecord(leg) &&
      connectId(leg.id) &&
      typeof leg.typeKey === 'string' &&
      (leg.startDate === null || typeof leg.startDate === 'string') &&
      measurement(leg.elapsedTimeS) &&
      measurement(leg.distanceM) &&
      (leg.stravaId === null ||
        (typeof leg.stravaId === 'string' && /^[1-9]\d*$/.test(leg.stravaId))),
  )
