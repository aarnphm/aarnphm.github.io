import type { StravaActivityDetail } from '../../plugins/stores/strava'
import type { TriNodeFactory } from './construction-contracts'
import { RUN_VENUE_PATHS, RUN_VENUE_VIEWBOX } from '../run-venue-drawing'
import { triText } from '../triathlon-i18n'

export const buildRunVenue = <N>(
  f: TriNodeFactory<N>,
  activity: StravaActivityDetail,
): N | null => {
  const venue = activity.runEnvironment
  if (activity.sport !== 'run' || !venue) return null

  const compact = activity.route.length >= 2
  const figure = f.el('figure', compact ? 'tri-run-venue tri-run-venue--compact' : 'tri-run-venue')
  const drawing = f.svg('svg', { viewBox: RUN_VENUE_VIEWBOX, 'aria-hidden': 'true' })
  for (const d of RUN_VENUE_PATHS[venue]) f.add(drawing, f.svg('path', { d }))

  const locale = f.presentation.locale
  const caption = [triText(locale, venue)]
  if (venue === 'track') {
    const length = activity.trackLengthM ?? 400
    const format = new Intl.NumberFormat(locale, { maximumFractionDigits: 2 })
    const assumed = activity.trackLengthM == null ? ` (${triText(locale, 'default')})` : ''
    caption.push(`${format.format(length)} m / ${triText(locale, 'lap')}${assumed}`)
    if (activity.distanceKm > 0) {
      const laps = (activity.distanceKm * 1000) / length
      caption.push(`≈ ${format.format(laps)} ${triText(locale, laps === 1 ? 'lap' : 'laps')}`)
    }
  }
  f.add(figure, drawing, f.el('figcaption', undefined, caption.join(' · ')))
  return figure
}
