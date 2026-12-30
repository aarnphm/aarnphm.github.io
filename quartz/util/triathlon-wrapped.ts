import type { Sport, StravaActivityDetail } from '../plugins/stores/strava'
import type { BestEffortsBlock } from './best-efforts'
import type { HighParkLoops } from './high-park-loops'
import type { TriathlonCalendar } from './triathlon-calendar'
import { shiftIsoDay } from './local-date'
import { triathlonActivityHref } from './triathlon-date-route'
import { wrappedPlaces, type WrappedPlace } from './triathlon-wrapped-places'
import { powerEntries, wrappedProgress, type WrappedProgress } from './triathlon-wrapped-progress'
import { wrappedRecords, type WrappedRecord } from './triathlon-wrapped-records'
import { wrappedWriting, type VaultWriting, type WrappedWriting } from './vault-writing'

type WrappedActivity = Pick<
  StravaActivityDetail,
  'id' | 'date' | 'sport' | 'distanceKm' | 'movingTimeS' | 'elevationM'
> &
  Partial<Pick<StravaActivityDetail, 'location' | 'virtual' | 'bestEfforts'>>

export interface WrappedSport {
  count: number
  km: number
  seconds: number
  climb: number
  longest: { date: string; km: number; href: string } | null
}

export interface WrappedYear {
  year: number
  month?: string
  first: string
  last: string
  count: number
  km: number
  seconds: number
  days: ({ date: string } & Record<Sport, number>)[]
  sports: Record<Sport, WrappedSport>
  streak: { start: string; end: string; count: number }
  mixed: number
  triple: number
  peak: { date: string; seconds: number; count: number }
  park: { laps: number; visits: number; estimated: number; km: number }
  places: WrappedPlace[]
  records: WrappedRecord[]
  progress?: WrappedProgress
  writing?: WrappedWriting
}

const emptySport = (): WrappedSport => ({ count: 0, km: 0, seconds: 0, climb: 0, longest: null })

/** Only offer periods with sessions. Keep raw activities out of the browser payload. */
export function wrappedEditions(
  details: readonly WrappedActivity[],
  loops: HighParkLoops,
  efforts: BestEffortsBlock,
  calendars: readonly TriathlonCalendar[],
  zoneFtp: number | null,
  writing: VaultWriting | null = null,
) {
  const editions = buildWrapped(details, loops, efforts)
  const months = Map.groupBy(details, item => item.date.slice(0, 7))
  for (const key of [...months.keys()].sort().reverse()) {
    const [month] = buildWrapped(months.get(key) ?? [], loops, efforts)
    if (month) editions.push({ ...month, month: key.slice(5) })
  }
  const tracked = new Set(details.map(activity => activity.id))
  const power = powerEntries(details)
  for (const edition of editions) {
    edition.progress = wrappedProgress(efforts, tracked, power, calendars, edition)
    if (edition === editions[0]) edition.progress.zoneFtp = zoneFtp
    const { year, month } = edition
    if (writing) edition.writing = wrappedWriting(writing, month ? `${year}-${month}` : `${year}`)
  }
  return editions
}

/** Feed entries use local dates; detail-only historical power anchors are outside this input. */
export function buildWrapped(
  details: readonly WrappedActivity[],
  loops: HighParkLoops,
  efforts?: BestEffortsBlock,
): WrappedYear[] {
  const seen = new Set<string>()
  const sessions = details
    .filter(
      (activity): activity is WrappedActivity & { sport: Sport } =>
        activity.sport === 'swim' || activity.sport === 'bike' || activity.sport === 'run',
    )
    .filter(({ id }) => {
      if (seen.has(id)) return false
      seen.add(id)
      return true
    })
    .sort((a, b) => a.date.localeCompare(b.date) || a.id.localeCompare(b.id))

  const parkByRide = new Map(loops.cycling.activities.map(visit => [visit.id, visit]))
  const years: WrappedYear[] = []
  for (const [year, entries] of Map.groupBy(sessions, entry => Number(entry.date.slice(0, 4)))) {
    const first = entries[0].date
    const season: WrappedYear = {
      year,
      first,
      last: entries[entries.length - 1].date,
      count: entries.length,
      km: 0,
      seconds: 0,
      days: [],
      sports: { swim: emptySport(), bike: emptySport(), run: emptySport() },
      streak: { start: first, end: first, count: 1 },
      mixed: 0,
      triple: 0,
      peak: { date: first, seconds: 0, count: 0 },
      park: { laps: 0, visits: 0, estimated: 0, km: 0 },
      places: wrappedPlaces(entries),
      records: efforts ? wrappedRecords(efforts, new Set(entries.map(entry => entry.id))) : [],
    }
    let streakStart = first
    let streakLength = 0
    let previous = first
    for (const [date, activities] of Map.groupBy(entries, entry => entry.date)) {
      const day = { date, swim: 0, bike: 0, run: 0 }
      const sportsToday = new Set<Sport>()
      for (const { id, sport, distanceKm, movingTimeS, elevationM } of activities) {
        const total = season.sports[sport]
        total.count++
        total.km += distanceKm
        total.seconds += movingTimeS
        total.climb += elevationM
        if (distanceKm > (total.longest?.km ?? 0)) {
          const href = triathlonActivityHref(date, id)
          if (href) total.longest = { date, km: distanceKm, href }
        }
        sportsToday.add(sport)
        day[sport] += movingTimeS
        season.km += distanceKm
        const visit = sport === 'bike' ? parkByRide.get(id) : undefined
        if (visit) {
          season.park.visits++
          season.park.laps += visit.laps
          season.park.km += visit.distanceKm
          if (visit.source === 'GPS estimate') season.park.estimated += visit.laps
        }
      }
      season.days.push(day)
      const seconds = day.swim + day.bike + day.run
      season.seconds += seconds
      if (seconds > season.peak.seconds || season.peak.count === 0)
        season.peak = { date, seconds, count: activities.length }
      if (sportsToday.size >= 2) season.mixed++
      if (sportsToday.size === 3) season.triple++
      if (shiftIsoDay(previous, 1) !== date) {
        streakStart = date
        streakLength = 0
      }
      streakLength++
      if (streakLength > season.streak.count)
        season.streak = { start: streakStart, end: date, count: streakLength }
      previous = date
    }
    years.push(season)
  }
  return years.reverse()
}
