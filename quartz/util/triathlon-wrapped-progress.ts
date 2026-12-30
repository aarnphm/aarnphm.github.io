import type { StravaActivityDetail } from '../plugins/stores/strava'
import type { BestEffortEntry, BestEffortsBlock } from './best-efforts'
import type { TriathlonCalendar } from './triathlon-calendar'
import { estimateFtpFromPowerCurve } from './cycling-ftp'
import { parseClockSeconds } from './duration'
import { shiftIsoDay } from './local-date'
import { compareStravaIds } from './strava-id'
import { TRI_RACE_DISTANCES } from './triathlon-calculator'
import { triathlonActivityHref } from './triathlon-date-route'

interface Mark {
  date: string
  value: number
  href: string
}

export interface FtpMark extends Mark {
  estimate: number
}

export interface PowerMark extends Mark {
  seconds: number
  baseline?: { date: string; value: number }
}

type Entry = Pick<BestEffortEntry, 'id' | 'date' | 'value'>

/** One window per cog of the poster's 12-speed cassette, smallest cog and shortest effort first. */
export const wrappedPowerSeconds = [
  5, 30, 60, 180, 360, 720, 1200, 1800, 2700, 3600, 5400, 7200,
] as const
/** Printed as fixed landmarks. Five minutes has no cog of its own. */
export const wrappedPowerFacts = [60, 300, 3600, 1200] as const

export interface WrappedProgress {
  zoneFtp?: number | null
  ftp: FtpMark[]
  power: PowerMark[]
  pace?: { km: number; best: Mark; baseline?: { date: string; value: number; race?: string } }
}

function bestOf(entries: Entry[], higher: boolean): Mark | undefined {
  if (!entries.length) return
  const { date, id, value } = entries.reduce((a, b) =>
    (higher ? b.value > a.value : b.value < a.value) ? b : a,
  )
  const href = triathlonActivityHref(date, id)
  if (href) return { date, value, href }
}

/** Best windows of every ride, by duration and in date order. */
export function powerEntries(
  details: readonly (Pick<StravaActivityDetail, 'id' | 'date' | 'sport'> &
    Partial<Pick<StravaActivityDetail, 'bestEfforts'>>)[],
): Map<number, Entry[]> {
  const entries = new Map<number, Entry[]>()
  for (const seconds of [...wrappedPowerSeconds, ...wrappedPowerFacts]) entries.set(seconds, [])
  const rides = details
    .filter(({ sport }) => sport === 'bike')
    .sort((a, b) => a.date.localeCompare(b.date) || compareStravaIds(a.id, b.id))
  for (const { id, date, bestEfforts } of rides)
    for (const { durationS, averageWatts } of bestEfforts?.power ?? [])
      if (averageWatts > 0) entries.get(durationS)?.push({ id, date, value: averageWatts })
  return entries
}

export function wrappedProgress(
  efforts: BestEffortsBlock,
  tracked: ReadonlySet<string>,
  power: ReadonlyMap<number, Entry[]>,
  calendars: readonly TriathlonCalendar[],
  edition: { year: number; month?: string },
): WrappedProgress {
  const { year, month } = edition
  const period = month ? year + '-' + month : String(year)
  const previous = month ? shiftIsoDay(period + '-01', -1).slice(0, 7) : null
  const category = (key: string) =>
    efforts.categories.find(c => c.key === key)?.efforts.filter(e => tracked.has(e.id)) ?? []
  const within = (all: Entry[], prefix = period) => all.filter(e => e.date.startsWith(prefix))
  const history = (all: Entry[], higher: boolean) => {
    const groups = Map.groupBy(within(all), entry => entry.date.slice(0, 7))
    const marks: Mark[] = []
    if (previous && groups.size) {
      const before = bestOf(within(all, previous), higher)
      if (before) marks.push(before)
    }
    for (const group of groups.values()) {
      const mark = bestOf(group, higher)
      if (mark) marks.push(mark)
    }
    return marks
  }
  // Use one estimate throughout. Device settings and inferred thresholds aren't test results.
  const ftp = history(category('bike:power:1200'), true).flatMap(mark => {
    const estimate = estimateFtpFromPowerCurve([{ s: 1200, w: mark.value }])
    return estimate ? [{ ...mark, estimate: estimate.watts }] : []
  })
  const progress: WrappedProgress = { ftp, power: [] }
  for (const [seconds, all] of power) {
    const best = bestOf(within(all), true)
    if (!best) continue
    const [first] = history(all, true)
    // A best set in the opening month has nothing earlier to beat.
    const earlier = first && first.date.slice(0, 7) !== best.date.slice(0, 7)
    const baseline = earlier ? { date: first.date, value: first.value } : undefined
    progress.power.push({ seconds, ...best, baseline })
  }

  // An official triathlon run includes the whole leg. Pair it only with later
  // recorded splits at exactly that distance, never with a GPS-short race trace.
  if (!month) {
    const events = calendars.find(c => c.year === year)?.events ?? []
    for (const { date, name, results } of events) {
      if (!date || !results?.run || !date.startsWith(period)) continue
      const km = TRI_RACE_DISTANCES.find(([key]) => key === results.distance)?.[3]
      const value = parseClockSeconds(results.run)
      if (!km || value <= 0) continue
      const leg = efforts.categories.find(c => c.sport === 'run' && c.distanceM === km * 1000)
      if (!leg) continue
      const best = bestOf(
        within(category(leg.key)).filter(e => e.date > date),
        false,
      )
      if (best) {
        progress.pace = { km, best, baseline: { date, value, race: name } }
        return progress
      }
    }
  }
  const splits = history(category('run:5K'), false)
  const best = splits.at(-1)
  if (best) progress.pace = { km: 5, best, baseline: splits.length > 1 ? splits[0] : undefined }
  return progress
}
