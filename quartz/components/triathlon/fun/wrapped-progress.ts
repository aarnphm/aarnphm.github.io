import type { WrappedProgress } from '../../../util/triathlon-wrapped-progress'
import type { WrappedStory } from './wrapped-stories'
import { clock, KM_TO_MI, shortDate } from '../../../util/triathlon-card/metric-text'
import { hms } from '../analytics/shared'

const month = (date: string) => shortDate(date).split(' ')[0]
const watts = (w: number) => w.toLocaleString('en-US') + ' W'
const difference = (n: number) =>
  n === 0 ? 'level with' : watts(Math.abs(n)) + (n > 0 ? ' above' : ' below')

export function progressStories(
  { ftp, power, pace, zoneFtp }: WrappedProgress,
  monthly: boolean,
  imperial: boolean,
) {
  const stories: WrappedStory[] = []
  if (power) {
    const { sprint, baseline, curve } = power
    const change = baseline
      ? difference(sprint.value - baseline.value) + ' ' + month(baseline.date) + '’s best.'
      : ''
    const caption =
      'Peak five-second power came on ' + shortDate(sprint.date) + (change ? ', ' + change : '.')
    stories.push({
      id: 'power',
      label: 'bike power',
      value: watts(sprint.value),
      headline: 'for five seconds.',
      caption,
      facts: curve.length
        ? curve.map(p => [p.seconds === 3600 ? '1 hour' : p.seconds / 60 + ' min', watts(p.watts)])
        : [['date', shortDate(sprint.date).toLowerCase()]],
      link: { text: 'open the ride', href: sprint.href },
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
