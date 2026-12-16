import {
  activityBridgeCreatedDestinations,
  activityBridgeReceiptForSource,
  type ActivityBridgeLedger,
  type ActivityBridgeWahooActivity,
} from '../../plugins/stores/activity-bridge'
import { normalizeKind, type RawStravaActivity } from '../../plugins/stores/strava'

interface Window {
  startDate: string
  elapsedTimeS: number | null
}
export interface Ride extends Window {
  wahoo?: ActivityBridgeWahooActivity
  strava?: RawStravaActivity
}
export interface Destination extends Window {
  sport: string | null
}

// Trainer distance can disagree substantially with virtual distance. Use the shorter
// recording for split rides; consecutive, non-overlapping rides remain independent.
export function sameRide(a: Window, b: Window): boolean {
  const start = Date.parse(a.startDate) / 1000
  const other = Date.parse(b.startDate) / 1000
  const first = a.elapsedTimeS ?? 0
  const second = b.elapsedTimeS ?? 0
  const overlap = Math.min(start + first, other + second) - Math.max(start, other)
  return Math.abs(start - other) <= 2 || (overlap > 0 && overlap >= Math.min(first, second) / 2)
}

export function planCycling(
  wahoo: readonly ActivityBridgeWahooActivity[],
  strava: readonly RawStravaActivity[],
  live: readonly Destination[],
  ledger: ActivityBridgeLedger,
): Ride[] {
  const garmin = live.filter(a => a.sport === 'bike')
  const mirrors = activityBridgeCreatedDestinations(ledger, 'wahoo')
  const plans: Ride[] = []
  for (const activity of wahoo) {
    if (activity.sport !== 'bike' || mirrors.has(activity.id)) continue
    if (!Number.isFinite(Date.parse(activity.startDate)))
      throw new Error('Invalid Wahoo ride start')
    if (
      garmin.some(g => sameRide(activity, g)) ||
      activityBridgeReceiptForSource(ledger, 'wahoo', activity.id, 'garmin')
    )
      continue
    if (!plans.some(p => sameRide(activity, p)))
      plans.push({
        wahoo: activity,
        startDate: activity.startDate,
        elapsedTimeS: activity.elapsedTimeS,
      })
  }
  const transferred = new Set(
    Object.values(ledger.receipts)
      .filter(r => r.destinationProvider === 'garmin')
      .map(r => r.stravaActivityId),
  )
  for (const activity of strava) {
    if (normalizeKind(activity.sportType) !== 'bike') continue
    if (!Number.isFinite(Date.parse(activity.startDate)))
      throw new Error('Invalid Strava ride start')
    const ride = {
      strava: activity,
      startDate: activity.startDate,
      elapsedTimeS: activity.elapsedTime || activity.movingTime,
    }
    if (garmin.some(g => sameRide(ride, g)) || transferred.has(activity.id)) continue
    const paired = plans.find(p => sameRide(p, ride))
    if (paired) paired.strava ??= activity
    else plans.push(ride)
  }
  return plans.sort((a, b) => Date.parse(a.startDate) - Date.parse(b.startDate))
}
