import type { StravaActivityDetail } from '../../plugins/stores/strava'
import type { TriNodeFactory } from './construction-contracts'
import { multisportKind, type GarminMultisportSession } from '../garmin-multisport'
import { triathlonActivityAnchor, triathlonActivityHref } from '../triathlon-date-route'
import { triText } from '../triathlon-i18n'
import { buildIcon, stravaActivityLink } from './activity-icons'
import { dist, zoneClock } from './metric-text'

const garminLink = (id: string) => ({
  href: 'https://connect.garmin.com/modern/activity/' + id.replace(/^connect:/, ''),
  target: '_blank',
  rel: 'noopener noreferrer',
  'data-no-popover': 'true',
})

const elapsed = (seconds: number | null) => (seconds == null ? '–' : zoneClock(seconds))

export function buildMultisport<N>(
  f: TriNodeFactory<N>,
  session: GarminMultisportSession,
  day: readonly StravaActivityDetail[],
  activityId?: string,
): N {
  const text = (key: string) => triText(f.presentation.locale, key)
  const name = 'Garmin ' + text('multisport')
  const summary = f.el('div', 'tri-multisport', undefined, {
    role: 'group',
    'aria-label': session.race ? name + ' · ' + text('race') : name,
    ...(session.race && { 'data-race': 'true' }),
  })
  const head = f.el('div', 'tri-multisport-head')
  const title = f.el('h2', 'tri-ana-block-title')
  f.add(title, f.el('a', undefined, name, garminLink(session.id)))
  f.add(head, title)
  if (!activityId) {
    const label = text('elapsed time')
    const total = f.el('span', 'tri-multisport-total', undefined, { title: label })
    const clock = f.svg('svg', {
      class: 'tri-ico',
      viewBox: '0 0 24 24',
      role: 'img',
      'aria-label': label,
    })
    f.add(clock, f.svg('path', { d: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 7v5l3 2' }))
    f.add(total, clock, f.el('span', undefined, elapsed(session.elapsedTimeS)))
    f.add(head, total)
  }
  f.add(summary, head)
  if (!session.legs.length) return summary

  const legs = f.el('div', 'tri-multisport-legs')
  let transition = 0
  for (const leg of session.legs) {
    const kind = multisportKind(leg.typeKey)
    const label =
      kind === 'transition' ? 'T' + ++transition : text(kind ?? leg.typeKey.replaceAll('_', ' '))
    if (activityId && leg.stravaId !== activityId) continue
    const detail = day.find(activity => activity.id === leg.stravaId)
    const href = detail && triathlonActivityHref(detail.date, detail.id)
    const transitionId = kind === 'transition' ? leg.stravaId : null
    const anchor = transitionId && triathlonActivityAnchor(transitionId)
    const sport = kind && kind !== 'transition' ? kind : null
    const time = elapsed(leg.elapsedTimeS)
    const distance =
      !detail && sport && leg.distanceM != null
        ? dist(f.presentation, leg.distanceM / 1000, sport)
        : null
    const link = f.el('a', 'tri-multisport-leg', undefined, {
      ...(transitionId && anchor
        ? { id: anchor, ...stravaActivityLink(transitionId) }
        : href
          ? { href, 'data-no-popover': 'true' }
          : garminLink(leg.id)),
      'aria-label': [label, time, distance].filter(Boolean).join(' · '),
      title: detail?.name ?? label + (anchor ? ' · Strava' : ' · Garmin Connect'),
    })
    const mark = f.el('span', 'tri-multisport-mark', sport ? undefined : label, {
      'aria-hidden': 'true',
    })
    if (sport) f.add(mark, buildIcon(f, sport, detail?.electric))
    f.add(link, mark, f.el('span', 'tri-multisport-time', time))
    if (distance) f.add(link, f.el('span', undefined, distance))
    f.add(legs, link)
  }
  f.add(summary, legs)
  return summary
}
