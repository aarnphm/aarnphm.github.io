import type { BestEffortEntry, BestEffortsBlock } from './best-efforts'
import type { TriathlonCalendar } from './triathlon-calendar'
import { estimateFtpFromPowerCurve } from './cycling-ftp'
import { parseClockSeconds } from './duration'
import { shiftIsoDay } from './local-date'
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

export interface WrappedProgress {
  zoneFtp?: number | null
  ftp: FtpMark[]
  power?: { sprint: Mark; baseline?: Mark; curve: { seconds: number; watts: number }[] }
  pace?: { km: number; best: Mark; baseline?: { date: string; value: number; race?: string } }
}

function bestOf(entries: BestEffortEntry[], higher: boolean): Mark | undefined {
  if (!entries.length) return
  const { date, id, value } = entries.reduce((a, b) =>
    (higher ? b.value > a.value : b.value < a.value) ? b : a,
  )
  const href = triathlonActivityHref(date, id)
  if (href) return { date, value, href }
}

export function wrappedProgress(
  efforts: BestEffortsBlock,
  tracked: ReadonlySet<string>,
  calendars: readonly TriathlonCalendar[],
  edition: { year: number; month?: string },
): WrappedProgress {
  const { year, month } = edition
  const period = month ? year + '-' + month : String(year)
  const previous = month ? shiftIsoDay(period + '-01', -1).slice(0, 7) : null
  const entries = (key: string, prefix = period) =>
    efforts.categories
      .find(c => c.key === key)
      ?.efforts.filter(e => tracked.has(e.id) && e.date.startsWith(prefix)) ?? []
  const watts = (seconds: number) => bestOf(entries('bike:power:' + seconds), true)
  const history = (key: string, higher: boolean) => {
    const groups = Map.groupBy(entries(key), entry => entry.date.slice(0, 7))
    const marks: Mark[] = []
    if (previous && groups.size) {
      const before = bestOf(entries(key, previous), higher)
      if (before) marks.push(before)
    }
    for (const group of groups.values()) {
      const mark = bestOf(group, higher)
      if (mark) marks.push(mark)
    }
    return marks
  }
  // Use one estimate throughout. Device settings and inferred thresholds aren't test results.
  const ftp = history('bike:power:1200', true).flatMap(mark => {
    const estimate = estimateFtpFromPowerCurve([{ s: 1200, w: mark.value }])
    return estimate ? [{ ...mark, estimate: estimate.watts }] : []
  })
  const progress: WrappedProgress = { ftp }
  const sprint = watts(5)
  if (sprint) {
    const months = history('bike:power:5', true)
    const curve = [60, 300, 3600].flatMap(seconds => {
      const mark = watts(seconds)
      return mark ? [{ seconds, watts: mark.value }] : []
    })
    progress.power = { sprint, baseline: months.length > 1 ? months[0] : undefined, curve }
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
      const category = efforts.categories.find(c => c.sport === 'run' && c.distanceM === km * 1000)
      if (!category) continue
      const best = bestOf(
        entries(category.key).filter(e => e.date > date),
        false,
      )
      if (best) {
        progress.pace = { km, best, baseline: { date, value, race: name } }
        return progress
      }
    }
  }
  const splits = history('run:5K', false)
  const best = splits.at(-1)
  if (best) progress.pace = { km: 5, best, baseline: splits.length > 1 ? splits[0] : undefined }
  return progress
}
