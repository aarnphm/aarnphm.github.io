import type { Sport } from '../../../plugins/stores/strava'
import type { WrappedYear } from '../../../util/triathlon-wrapped'
import type { FtpMark } from '../../../util/triathlon-wrapped-progress'
import { KM_TO_MI, M_TO_FT, shortDate } from '../../../util/triathlon-card/metric-text'
import { triathlonDayHrefFromReference } from '../../../util/triathlon-date-route'
import { hms } from '../analytics/shared'
import { progressStories } from './wrapped-progress'
import { writingStories } from './wrapped-writing'

interface Weekday {
  name: string
  days: number
  seconds: number
  swim: number
  bike: number
  run: number
}

export type WrappedStory = {
  label: string
  value: string
  headline: string
  caption: string
  facts: [label: string, value: string][]
  link?: { text: string; href: string }
  /** First and last day, when they differ from the training log's. */
  range?: [first: string, last: string]
} & (
  | { id: 'words' | 'topics' | 'notes' | 'burst' }
  | { id: Sport | 'year' | 'streak' | 'mix' | 'park' | 'peak' | 'places' }
  | { id: 'power' }
  | { id: 'pace'; gain: number; splits: [earlier: string | null, best: string]; unit: string }
  | { id: 'ftp'; ftp: FtpMark[] }
  | { id: 'prs'; sport: 'run' | 'bike'; seconds: number; saved: number | null }
  | { id: 'week'; week: Weekday[] }
)

export const stamp = (date: string) => shortDate(date).toLowerCase()

const format = (n: number, digits = 0) =>
  n.toLocaleString('en-US', { maximumFractionDigits: digits })
const count = (n: number, noun: string) => `${format(n)} ${noun}${n === 1 ? '' : 's'}`
const duration = (seconds: number) => {
  if (seconds < 60) return `${Math.round(seconds)} s`
  const minutes = Math.round(seconds / 60)
  if (minutes < 60) return `${minutes} min`
  return `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, '0')}m`
}

/** `gear` counts cogs from the smallest and picks the bike power window. */
export function wrappedStories(year: WrappedYear, imperial: boolean, gear = 0): WrappedStory[] {
  const { sports, streak, peak, mixed, triple, park, days, places, records } = year
  const distance = (km: number, sport?: Sport) => {
    if (sport === 'swim') return `${format(km * 1000)} m`
    const n = imperial ? km * KM_TO_MI : km
    return `${format(n, n < 10 ? 2 : n < 1000 ? 1 : 0)} ${imperial ? 'mi' : 'km'}`
  }
  const span = 1 + (Date.parse(year.last) - Date.parse(year.first)) / 86_400_000
  const log = {
    href: '/triathlon/on/' + year.year + (year.month ? '/' + year.month : ''),
    text: 'activity log',
  }
  const moving = duration(year.seconds)
  const stories: WrappedStory[] = [
    {
      id: 'year',
      label: year.month ? 'the month' : 'the year',
      value: distance(year.km),
      headline: span === 1 ? `all on ${stamp(year.first)}.` : year.month ? `in ${span} days.` : '',
      caption:
        span === days.length
          ? span === 1
            ? `${count(year.count, 'session')} on ${shortDate(year.first)}.`
            : `A swim, ride or run every day. All ${span} of them.`
          : `${count(sports.swim.count, 'swim')}, ${count(sports.bike.count, 'ride')} and ${count(sports.run.count, 'run')}.`,
      facts: [
        ['sessions', format(year.count)],
        ['active days', format(days.length)],
        ['moving', moving],
      ],
      link: log,
    },
  ]
  const names = { swim: 'swim', bike: 'ride', run: 'run' }
  for (const sport of ['swim', 'bike', 'run'] satisfies Sport[]) {
    const { count: sessions, seconds, km, longest, climb } = sports[sport]
    if (!sessions) continue
    const value = distance(km, sport)
    const record = longest ? distance(longest.km, sport) : '–'
    const average = distance(km / sessions, sport)
    const totals = count(sessions, names[sport])
    const titles = {
      swim: 'back and forth.',
      bike: seconds > year.seconds / 2 ? 'a slight bias toward bikes.' : 'on two wheels.',
      run: sessions > 1 ? `in ${sessions} instalments.` : 'one run.',
    }
    let caption = `${totals}, averaging ${average} each.`
    if (sport === 'swim' && longest && sessions > 1)
      caption = `An average swim was ${average}. Then there was ${shortDate(longest.date)}: ${record} in one swim.`
    if (sport === 'bike' && year.seconds) {
      caption = `${format((100 * seconds) / year.seconds)}% of the time was on the bike.`
      if (climb > 0)
        caption += ` The climbs added up to ${format(climb * (imperial ? M_TO_FT : 1))} ${imperial ? 'ft' : 'm'}.`
    }
    if (sport === 'run' && km >= 42.195)
      caption = `${format(km / 42.195, 1)} marathons’ worth, averaging ${average} per run.`
    stories.push({
      id: sport,
      label: sport,
      headline: titles[sport],
      value,
      caption,
      facts: [
        [names[sport] + 's', format(sessions)],
        ['moving', duration(seconds)],
        ['longest', record],
      ],
      link: longest
        ? { text: `longest ${names[sport]} · ${stamp(longest.date)}`, href: longest.href }
        : log,
    })
  }
  if (records.length) {
    const best = records.find(record => record.improvementS !== null) ?? records[0]
    const others = records.filter(record => record !== best)
    const label = (name: string) =>
      name === 'Half marathon' ? 'half' : name === '10 mile' ? '10 mi' : name
    const sport = best.sport === 'bike' ? 'ride' : 'run'
    const pr = best.improvementS
    const delta = (seconds: number) => (seconds < 60 ? count(seconds, 'second') : hms(seconds))
    const together = others.find(r => r.href === best.href && r.improvementS)
    const caption = together?.improvementS
      ? `The same ${sport} took ${delta(together.improvementS)} off the ${label(together.label)} on ${shortDate(best.date)}.`
      : `Fastest ${label(best.label)} split in the ${year.month ? 'month' : 'year'}, on ${shortDate(best.date)}.`
    stories.push({
      id: 'prs',
      sport: best.sport,
      seconds: best.seconds,
      saved: pr,
      label: pr ? `${sport} PRs` : `${sport} bests`,
      value: `${label(best.label)} in ${hms(best.seconds)}`,
      headline: pr ? `${delta(pr)} off the previous best.` : `on ${stamp(best.date)}.`,
      caption,
      facts: others.length
        ? others.map(r => [label(r.label) + (r.improvementS ? ' PR' : ''), hms(r.seconds)])
        : [
            ['date', stamp(best.date)],
            ['split', label(best.label)],
            ['time', hms(best.seconds)],
          ],
      link: { text: `open the ${sport}`, href: best.href },
    })
  }
  if (year.progress) stories.push(...progressStories(year.progress, !!year.month, imperial, gear))
  if (places.length) {
    const starts = places.reduce((n, place) => n + place.sessions, 0)
    const home = places[0]
    const newest = places.reduce((a, b) => (a.first > b.first ? a : b))
    stories.push({
      id: 'places',
      label: 'places',
      value: places.length === 1 ? home.name : count(places.length, 'place'),
      headline:
        places.length === 1
          ? `${count(starts, 'start')} here.`
          : `${home.sessions} of ${starts} starts in ${home.name}.`,
      caption:
        `${starts} of ${year.count} sessions had a named starting point.` +
        (places.length > 1 ? ` The newest is ${newest.name}.` : ''),
      facts:
        places.length === 1
          ? [
              ['starts', format(starts)],
              ['first', stamp(home.first)],
              ['last', stamp(home.last)],
            ]
          : places.slice(0, 3).map(place => [place.name, count(place.sessions, 'start')]),
      link: {
        text: `first start · ${stamp(newest.first)}`,
        href: triathlonDayHrefFromReference(newest.first) ?? log.href,
      },
    })
  }
  if (park.laps) {
    stories.push({
      id: 'park',
      label: 'High Park',
      value: count(park.laps, 'lap'),
      headline: 'one more lap.',
      caption:
        `${distance(park.km)} on the same loop. That’s ${format(park.laps / park.visits, 1)} laps per ride on average.` +
        (park.estimated ? ` ${count(park.estimated, 'lap')} estimated from GPS.` : ''),
      facts: [
        ['rides', format(park.visits)],
        ['distance', distance(park.km)],
        ['GPS est.', count(park.estimated, 'lap')],
      ],
      link: { text: 'lap log', href: '/triathlon/fun#high-park' },
    })
  }
  if (mixed)
    stories.push({
      id: 'mix',
      label: 'multisport',
      value: count(mixed, 'day'),
      headline: 'so much laundry.',
      caption:
        `Two sports on ${count(mixed - triple, 'day')}.` +
        (triple ? ` All three on another ${triple}.` : ''),
      facts: [
        ['one sport', format(days.length - mixed)],
        ['two sports', format(mixed - triple)],
        ['all three', format(triple)],
      ],
      link: log,
    })
  if (streak.count > 1)
    stories.push({
      id: 'streak',
      label: 'longest streak',
      value: count(streak.count, 'day'),
      headline: 'see you tomorrow.',
      caption: `${shortDate(streak.start)} to ${shortDate(streak.end)}. A swim, ride or run every day.`,
      facts: [
        ['first', stamp(streak.start)],
        ['last', stamp(streak.end)],
        [
          'moving',
          duration(
            days.reduce(
              (s, day) =>
                day.date >= streak.start && day.date <= streak.end
                  ? s + day.swim + day.bike + day.run
                  : s,
              0,
            ),
          ),
        ],
      ],
      link: { href: triathlonDayHrefFromReference(streak.start) ?? log.href, text: 'day one' },
    })
  if (peak.seconds > 0) {
    const longest = sports.bike.longest
    const ride = peak.count === 1 && longest?.date === peak.date
    stories.push({
      id: 'peak',
      label: 'biggest day',
      value: duration(peak.seconds),
      headline:
        peak.seconds > 43200 ? `over half of ${stamp(peak.date)}.` : `on ${stamp(peak.date)}.`,
      caption: ride
        ? `${distance(longest.km)} in one ride. Stops were extra.`
        : `${shortDate(peak.date)} had the most moving time: ${duration(peak.seconds)} across ${count(peak.count, 'session')}.`,
      facts: [
        ['date', stamp(peak.date)],
        ['sessions', format(peak.count)],
        ['of 24h', format((100 * peak.seconds) / 86400, 1) + '%'],
      ],
      link: { href: triathlonDayHrefFromReference(peak.date) ?? log.href, text: 'open the day' },
    })
  }
  if (year.seconds && days.length > 1) {
    const week = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday'].map(
      name => ({ name, days: 0, seconds: 0, swim: 0, bike: 0, run: 0 }),
    )
    for (const day of days) {
      const slot = week[(new Date(day.date).getUTCDay() + 6) % 7]
      slot.days++
      slot.swim += day.swim
      slot.bike += day.bike
      slot.run += day.run
      slot.seconds += day.swim + day.bike + day.run
    }
    const busy = week.reduce((a, b) => (a.seconds >= b.seconds ? a : b))
    stories.push({
      id: 'week',
      week,
      label: 'by weekday',
      value: busy.name + (busy.days === 1 ? '' : 's'),
      headline: `${duration(busy.seconds)} in all.`,
      caption: `${count(busy.days, busy.name[0].toUpperCase() + busy.name.slice(1))}, averaging ${duration(busy.seconds / busy.days)} each. That’s ${format((100 * busy.seconds) / year.seconds)}% of all training time.`,
      facts: (['swim', 'bike', 'run'] satisfies Sport[]).map(sport => [
        sport,
        busy[sport] ? duration(busy[sport]) : '–',
      ]),
      link: log,
    })
  }
  if (year.writing) stories.push(...writingStories(year.writing, !!year.month))
  return stories
}
