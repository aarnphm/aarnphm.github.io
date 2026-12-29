/**
 * First-party analytics shared by the page script (site-analytics.inline.ts), the /stats page
 * (components/site-stats) and the worker (worker/site-analytics.ts). Events go to the site's own
 * origin, so ad blockers that drop third-party beacons keep them.
 */

/** Collector path. A bare name keeps it clear of generic "analytics"/"event"/"collect" filter rules. */
export const SITE_ANALYTICS_PATH = '/api/rx'
export const SITE_ANALYTICS_STATS_PATH = '/api/stats'
export const SITE_ANALYTICS_PAGE_PATH = '/stats'

export const SITE_ANALYTICS_HOSTS = [
  'aarnphm.xyz',
  'notes.aarnphm.xyz',
  'stream.aarnphm.xyz',
  't.aarnphm.xyz',
] as const

export type SiteAnalyticsHost = (typeof SITE_ANALYTICS_HOSTS)[number]

export const SITE_ANALYTICS_EVENTS = ['pageview', '404', 'outbound'] as const

export type SiteAnalyticsEvent = (typeof SITE_ANALYTICS_EVENTS)[number]

export const SITE_ANALYTICS_PERIODS = ['24h', '7d', '30d', '90d', '12mo', 'all'] as const

export type SiteAnalyticsPeriod = (typeof SITE_ANALYTICS_PERIODS)[number]

export const SITE_ANALYTICS_BREAKDOWNS = [
  'pages',
  'sources',
  'countries',
  'devices',
  'browsers',
  'os',
  'hosts',
  'outbound',
  'notFound',
] as const

export type SiteAnalyticsBreakdown = (typeof SITE_ANALYTICS_BREAKDOWNS)[number]

/** `visitors` counts each visitor once per day. It is null where Plausible kept no such count. */
export type SiteAnalyticsCounts = { views: number; visitors: number | null }

export type SiteAnalyticsRow = SiteAnalyticsCounts & { key: string }

export type SiteAnalyticsPoint = SiteAnalyticsCounts & { t: string }

export type SiteAnalyticsLists = Record<SiteAnalyticsBreakdown, SiteAnalyticsRow[]>

export type SiteAnalyticsStats = {
  period: SiteAnalyticsPeriod
  host: SiteAnalyticsHost | null
  bucket: 'hour' | 'day' | 'week' | 'month'
  totals: SiteAnalyticsCounts & { live: number }
  series: SiteAnalyticsPoint[]
} & SiteAnalyticsLists

/** localStorage key that stops this browser from sending events, like plausible_ignore. */
export const SITE_ANALYTICS_IGNORE_KEY = 'site-analytics:ignore'

export function isSiteAnalyticsHost(hostname: string): hostname is SiteAnalyticsHost {
  return (SITE_ANALYTICS_HOSTS as readonly string[]).includes(hostname)
}

export function isSiteAnalyticsEvent(value: unknown): value is SiteAnalyticsEvent {
  return (SITE_ANALYTICS_EVENTS as readonly unknown[]).includes(value)
}

export function isSiteAnalyticsPeriod(value: unknown): value is SiteAnalyticsPeriod {
  return (SITE_ANALYTICS_PERIODS as readonly unknown[]).includes(value)
}

/** The missing path a 404 page reports: decoded, without a trailing slash. */
export function missingPagePath(pathname: string): string {
  let path = pathname
  try {
    path = decodeURIComponent(path)
  } catch {}
  return path.length > 1 ? path.replace(/\/$/, '') : path
}

/** utm_source (or ref/source) first, then the external referrer host; '' is direct. */
export function trafficSource(tag: string | null | undefined, referrer: string | null): string {
  const named = tag?.trim().toLowerCase()
  if (named) return named.slice(0, 96)
  if (!referrer) return ''
  let host: string
  try {
    host = new URL(referrer).hostname.toLowerCase()
  } catch {
    return ''
  }
  return isSiteAnalyticsHost(host) ? '' : host.replace(/^www\./, '').slice(0, 96)
}

export function pagePath(pathname: string): string {
  return (pathname.replace(/\/+$/, '') || '/').slice(0, 512)
}

export const DAY_MS = 86_400_000

export function shiftDay(day: string, days: number): string {
  return new Date(Date.parse(`${day}T00:00:00Z`) + days * DAY_MS).toISOString().slice(0, 10)
}
