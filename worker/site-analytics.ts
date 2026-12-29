import type { SiteAnalyticsEnv } from './site-analytics/env'
import {
  isSiteAnalyticsEvent,
  isSiteAnalyticsHost,
  pagePath,
  SITE_ANALYTICS_PAGE_PATH,
  SITE_ANALYTICS_PATH,
  SITE_ANALYTICS_STATS_PATH,
  trafficSource,
  type SiteAnalyticsEvent,
  type SiteAnalyticsHost,
} from '../quartz/util/site-analytics'
import { isAgentUserAgent } from './request-utils'
import { siteStatsPage } from './site-analytics/page'
import { handleSiteAnalyticsStats } from './site-analytics/stats'

/**
 * Plausible-style analytics on Workers Analytics Engine.
 *
 * POST /api/rx    one event from quartz/components/scripts/site-analytics.inline.ts
 * GET  /api/stats aggregates for /stats, behind ANALYTICS_READ_KEY
 * GET  /stats     the dashboard page
 * nightly         finished days are copied to D1, which also holds the Plausible history
 *
 * Visitors are counted without cookies: sha256(daily salt | ip | user agent), the salt random per
 * UTC day and kept in KV for two days, so a hash can't be linked across days once the salt expires.
 *
 * Data point layout in the `site_analytics` dataset:
 *   index1 host
 *   blob1 event · blob2 host · blob3 path · blob4 source · blob5 country · blob6 device
 *   blob7 browser · blob8 os · blob9 visitor hash · blob10 target (outbound url, missing path)
 *   double1 1
 */

const MAX_BODY_BYTES = 4096
const SALT_PREFIX = 'site-analytics:salt:'
const SALT_TTL_SECONDS = 2 * 24 * 60 * 60
const BOT_USER_AGENT =
  /bot\b|bot\/|crawl|spider|slurp|headless|lighthouse|pagespeed|gtmetrix|prerender|phantomjs|puppeteer|playwright|selenium|uptime|monitor|curl\/|wget\/|python|httpclient|okhttp|axios|node-fetch|go-http|java\//i
const SOURCE_PARAMS = ['utm_source', 'ref', 'source'] as const

const noStore = { 'Cache-Control': 'no-store' }

export type SiteAnalyticsPoint = {
  event: SiteAnalyticsEvent
  host: SiteAnalyticsHost
  path: string
  source: string
  country: string
  device: string
  browser: string
  os: string
  visitor: string
  target: string
}

type EventPayload = {
  event: SiteAnalyticsEvent
  url: URL
  referrer: string | null
  width: number | null
  target: string
}

export function readEventPayload(value: unknown): EventPayload | null {
  if (!value || typeof value !== 'object') return null
  const record = value as Record<string, unknown>
  if (!isSiteAnalyticsEvent(record.n) || typeof record.u !== 'string') return null
  let url: URL
  try {
    url = new URL(record.u)
  } catch {
    return null
  }
  if (!isSiteAnalyticsHost(url.hostname)) return null
  const width =
    typeof record.w === 'number' && Number.isFinite(record.w) && record.w > 0 && record.w < 20000
      ? record.w
      : null
  const referrer = typeof record.r === 'string' && record.r.length <= 2048 ? record.r : null
  let target = ''
  if (record.n === 'outbound') {
    if (typeof record.t !== 'string') return null
    try {
      const outbound = new URL(record.t)
      if (outbound.protocol !== 'http:' && outbound.protocol !== 'https:') return null
      target = `${outbound.origin}${outbound.pathname}`.slice(0, 1024)
    } catch {
      return null
    }
  } else if (record.n === '404') {
    if (typeof record.t !== 'string' || !record.t.startsWith('/')) return null
    target = record.t.slice(0, 1024)
  }
  return { event: record.n, url, referrer, width, target }
}

/** Plausible's width buckets; it files laptops under Desktop. */
export function deviceClass(width: number | null): string {
  if (width == null) return 'Unknown'
  if (width < 576) return 'Mobile'
  if (width < 992) return 'Tablet'
  return 'Desktop'
}

export function browserName(userAgent: string): string {
  if (/Edg(?:e|A|iOS)?\//.test(userAgent)) return 'Edge'
  if (/OPR\/|Opera/.test(userAgent)) return 'Opera'
  if (/SamsungBrowser\//.test(userAgent)) return 'Samsung Internet'
  if (/Firefox\/|FxiOS\//.test(userAgent)) return 'Firefox'
  if (/Chrome\/|CriOS\/|Chromium\//.test(userAgent)) return 'Chrome'
  if (/Safari\//.test(userAgent)) return 'Safari'
  return 'Other'
}

export function osName(userAgent: string): string {
  if (/iPhone|iPad|iPod/.test(userAgent)) return 'iOS'
  if (/Android/.test(userAgent)) return 'Android'
  if (/CrOS/.test(userAgent)) return 'ChromeOS'
  if (/Mac OS X|Macintosh/.test(userAgent)) return 'macOS'
  if (/Windows/.test(userAgent)) return 'Windows'
  if (/Linux/.test(userAgent)) return 'Linux'
  return 'Other'
}

const sourceTag = (url: URL) =>
  SOURCE_PARAMS.map(param => url.searchParams.get(param)).find(value => value?.trim())

export function isBotUserAgent(userAgent: string): boolean {
  return !userAgent || BOT_USER_AGENT.test(userAgent)
}

const hex = (bytes: ArrayBuffer | Uint8Array) =>
  Array.from(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes), byte =>
    byte.toString(16).padStart(2, '0'),
  ).join('')

const salts = new Map<string, Promise<string>>()

async function loadSalt(kv: KVNamespace, day: string): Promise<string> {
  const key = `${SALT_PREFIX}${day}`
  const stored = await kv.get(key)
  if (stored) return stored
  const salt = hex(crypto.getRandomValues(new Uint8Array(32)))
  await kv.put(key, salt, { expirationTtl: SALT_TTL_SECONDS })
  return salt
}

export function dailySalt(kv: KVNamespace, now: Date): Promise<string> {
  const day = now.toISOString().slice(0, 10)
  let salt = salts.get(day)
  if (!salt) {
    if (salts.size > 2) salts.clear()
    salt = loadSalt(kv, day).catch(error => {
      salts.delete(day)
      throw error
    })
    salts.set(day, salt)
  }
  return salt
}

export async function visitorHash(salt: string, ip: string, userAgent: string): Promise<string> {
  const digest = await crypto.subtle.digest(
    'SHA-256',
    new TextEncoder().encode(`${salt}|${ip}|${userAgent}`),
  )
  return hex(digest).slice(0, 16)
}

export function dataPoint(point: SiteAnalyticsPoint): AnalyticsEngineDataPoint {
  return {
    indexes: [point.host],
    blobs: [
      point.event,
      point.host,
      point.path,
      point.source,
      point.country,
      point.device,
      point.browser,
      point.os,
      point.visitor,
      point.target,
    ],
    doubles: [1],
  }
}

async function readBody(request: Request): Promise<unknown> {
  const length = Number(request.headers.get('Content-Length') ?? 0)
  if (length > MAX_BODY_BYTES) return null
  const text = await request.text()
  if (text.length > MAX_BODY_BYTES) return null
  try {
    return JSON.parse(text)
  } catch {
    return null
  }
}

export async function handleSiteAnalyticsEvent(
  request: Request,
  env: SiteAnalyticsEnv,
  now = new Date(),
): Promise<Response> {
  if (request.method !== 'POST') {
    return new Response('method not allowed', {
      status: 405,
      headers: { ...noStore, Allow: 'POST' },
    })
  }
  const accepted = new Response(null, { status: 202, headers: noStore })
  const origin = request.headers.get('Origin')
  if (origin) {
    try {
      if (!isSiteAnalyticsHost(new URL(origin).hostname)) return accepted
    } catch {
      return accepted
    }
  }
  const userAgent = request.headers.get('User-Agent') ?? ''
  if (isBotUserAgent(userAgent) || isAgentUserAgent(request)) return accepted
  const payload = readEventPayload(await readBody(request))
  if (!payload || !env.SITE_ANALYTICS) return accepted

  const ip = request.headers.get('CF-Connecting-IP') ?? ''
  const salt = await dailySalt(env.OAUTH_KV, now)
  const cf = request.cf as { country?: string } | undefined
  env.SITE_ANALYTICS.writeDataPoint(
    dataPoint({
      event: payload.event,
      host: payload.url.hostname as SiteAnalyticsHost,
      path: pagePath(payload.url.pathname),
      source: trafficSource(sourceTag(payload.url), payload.referrer),
      country: cf?.country ?? 'XX',
      device: deviceClass(payload.width),
      browser: browserName(userAgent),
      os: osName(userAgent),
      visitor: await visitorHash(salt, ip, userAgent),
      target: payload.target,
    }),
  )
  return accepted
}

/** Routes the collector, the stats API and the dashboard page; null for any other path. */
export async function handleSiteAnalyticsRequest(
  request: Request,
  url: URL,
  env: SiteAnalyticsEnv,
): Promise<Response | null> {
  switch (url.pathname) {
    case SITE_ANALYTICS_PATH:
      return handleSiteAnalyticsEvent(request, env)
    case SITE_ANALYTICS_STATS_PATH:
      return handleSiteAnalyticsStats(request, env)
    case SITE_ANALYTICS_PAGE_PATH: {
      if (request.method !== 'GET' && request.method !== 'HEAD') return null
      return siteStatsPage(request, url, env)
    }
    default:
      return null
  }
}
