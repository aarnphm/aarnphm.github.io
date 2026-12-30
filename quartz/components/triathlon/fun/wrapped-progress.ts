import type { WrappedStory } from './wrapped-stories'
import { clock, KM_TO_MI, shortDate } from '../../../util/triathlon-card/metric-text'
import {
  wrappedPowerFacts,
  wrappedPowerSeconds,
  type WrappedProgress,
} from '../../../util/triathlon-wrapped-progress'
import { hms } from '../analytics/shared'

const month = (date: string) => shortDate(date).split(' ')[0]
const watts = (w: number) => w.toLocaleString('en-US') + ' W'
const difference = (n: number) =>
  n === 0 ? 'level with' : watts(Math.abs(n)) + (n > 0 ? ' above' : ' below')

const words: Record<number, string> = { 1: 'one', 2: 'two', 3: 'three', 5: 'five', 6: 'six' }
const effort = (seconds: number) => {
  const [n, unit] =
    seconds < 60
      ? [seconds, 'second']
      : seconds % 3600
        ? [seconds / 60, 'minute']
        : [seconds / 3600, 'hour']
  const name = words[n] ?? String(n)
  return { adjective: name + '-' + unit, span: name + ' ' + unit + (n === 1 ? '' : 's') }
}

export function progressStories(
  { ftp, power, pace, zoneFtp }: WrappedProgress,
  monthly: boolean,
  imperial: boolean,
  gear: number,
) {
  const stories: WrappedStory[] = []
  if (power.length) {
    const seconds = wrappedPowerSeconds[gear]
    const best = power.find(mark => mark.seconds === seconds)
    const { adjective, span } = effort(seconds)
    const change = best?.baseline
      ? ', ' +
        difference(best.value - best.baseline.value) +
        ' ' +
        month(best.baseline.date) +
        '’s best.'
      : '.'
    const landmarks = wrappedPowerFacts
      .flatMap(fact => power.filter(mark => mark.seconds === fact && fact !== seconds))
      .slice(0, 3)
      .sort((a, b) => a.seconds - b.seconds)
    stories.push({
      id: 'power',
      label: 'bike power',
      value: best ? watts(best.value) : '–',
      headline: best ? `for ${span}.` : `no ${adjective} effort.`,
      caption: best
        ? `Peak ${adjective} power came on ${shortDate(best.date)}${change}`
        : `No ride here recorded power for ${span}.`,
      facts: landmarks.length
        ? landmarks.map(mark => [
            mark.seconds === 3600 ? '1 hour' : mark.seconds / 60 + ' min',
            watts(mark.value),
          ])
        : [['date', best ? shortDate(best.date).toLowerCase() : '–']],
      link: best && { text: 'open the ride', href: best.href },
    })
  }
  const last = ftp.at(-1)
  if (last) {
    const first = ftp[0]
    const peak = monthly ? last : ftp.reduce((a, b) => (a.estimate >= b.estimate ? a : b))
    const gap = last.estimate - first.estimate
    const caption =
      'Each estimate is 95% of the month’s best 20-minute power.' +
      (zoneFtp ? ' Training zones use ' + watts(zoneFtp) + '.' : '')
    stories.push({
      id: 'ftp',
      ftp,
      label: 'est. FTP',
      value: (ftp.length > 1 ? first.estimate + ' → ' : '') + watts(last.estimate),
      headline:
        ftp.length < 2
          ? 'from the best 20 minutes.'
          : monthly
            ? (gap ? watts(Math.abs(gap)) + (gap > 0 ? ' up' : ' down') : 'unchanged') +
              ' from ' +
              month(first.date).toLowerCase() +
              '.'
            : 'peaked at ' + watts(peak.estimate) + ' in ' + month(peak.date).toLowerCase() + '.',
      caption,
      facts: [
        ['best 20 min', watts(peak.value)],
        ['est. FTP', watts(peak.estimate)],
        zoneFtp ? ['zone FTP', watts(zoneFtp)] : ['date', shortDate(peak.date).toLowerCase()],
      ],
      link: { text: shortDate(peak.date).toLowerCase() + ' ride', href: peak.href },
    })
  }
  if (pace) {
    const { km, best, baseline } = pace
    const distance = km + 'K'
    const race = baseline?.race
    const unit = imperial ? '/mi' : '/km'
    const split = (time: number) => clock(time / (km * (imperial ? KM_TO_MI : 1)))
    const delta = baseline ? best.value - baseline.value : 0
    const gap = Math.abs(delta)
    const change = delta === 0 ? 'the same time' : hms(gap) + (delta < 0 ? ' less' : ' more')
    const caption =
      race && baseline
        ? `At ${race} on ${shortDate(baseline.date)}, the run came after the swim and bike. On ${shortDate(best.date)}, the same distance took ${change}.`
        : baseline
          ? `${month(best.date)}’s fastest ${distance} took ${change} ${delta ? 'than' : 'as'} ${month(baseline.date)}’s.`
          : `${distance} in ${hms(best.value)} on ${shortDate(best.date)}.`
    stories.push({
      id: 'pace',
      gain: baseline ? baseline.value / best.value : 1,
      splits: [baseline ? split(baseline.value) : null, split(best.value)],
      unit: imperial ? 'mile' : 'km',
      label: race ? 'race pace' : distance + ' pace',
      value: (baseline ? split(baseline.value) + ' → ' : '') + split(best.value) + unit,
      headline: race
        ? `the race ${distance} and the fastest ${distance} since.`
        : `fastest ${distance} split.`,
      caption,
      facts: baseline
        ? [
            [race ? 'race leg' : month(baseline.date).toLowerCase(), hms(baseline.value)],
            [shortDate(best.date).toLowerCase(), hms(best.value)],
            ['gap', hms(gap)],
          ]
        : [
            ['date', shortDate(best.date).toLowerCase()],
            ['distance', distance],
            ['time', hms(best.value)],
          ],
      link: { text: 'open the run', href: best.href },
    })
  }
  return stories
}
