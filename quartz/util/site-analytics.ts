/**
 * First-party analytics shared by the page script (site-analytics.inline.ts) and the worker
 * collector (worker/site-analytics.ts). Events go to the site's own origin, so ad blockers that
 * drop third-party beacons keep them.
 */

/** Collector path. A bare name keeps it clear of generic "analytics"/"event"/"collect" filter rules. */
export const SITE_ANALYTICS_PATH = '/api/rx'

export const SITE_ANALYTICS_HOSTS = [
  'aarnphm.xyz',
  'notes.aarnphm.xyz',
  'stream.aarnphm.xyz',
  't.aarnphm.xyz',
] as const

export type SiteAnalyticsHost = (typeof SITE_ANALYTICS_HOSTS)[number]

export const SITE_ANALYTICS_EVENTS = ['pageview', '404', 'outbound'] as const

export type SiteAnalyticsEvent = (typeof SITE_ANALYTICS_EVENTS)[number]

/** localStorage key that stops this browser from sending events, like plausible_ignore. */
export const SITE_ANALYTICS_IGNORE_KEY = 'site-analytics:ignore'

export function isSiteAnalyticsHost(hostname: string): hostname is SiteAnalyticsHost {
  return (SITE_ANALYTICS_HOSTS as readonly string[]).includes(hostname)
}

export function isSiteAnalyticsEvent(value: unknown): value is SiteAnalyticsEvent {
  return (SITE_ANALYTICS_EVENTS as readonly unknown[]).includes(value)
}

/** The missing path a 404 page reports: decoded, without a trailing slash. */
export function missingPagePath(pathname: string): string {
  let path = pathname
  try {
    path = decodeURIComponent(path)
  } catch {}
  return path.length > 1 ? path.replace(/\/$/, '') : path
}
