import {
  isSiteAnalyticsEvent,
  isSiteAnalyticsHost,
  SITE_ANALYTICS_HOSTS,
  SITE_ANALYTICS_PATH,
  type SiteAnalyticsEvent,
  type SiteAnalyticsHost,
} from '../quartz/util/site-analytics'
import { isAgentUserAgent } from './request-utils'
import { siteAnalyticsPageHtml } from './site-analytics-page'

/**
 * Plausible-style analytics on Workers Analytics Engine.
 *
 * POST /api/rx    one event from quartz/components/scripts/site-analytics.inline.ts
 * GET  /api/stats aggregates for /stats, behind ANALYTICS_READ_KEY
 * GET  /stats     the dashboard page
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

export const SITE_ANALYTICS_DATASET = 'site_analytics'
export const SITE_ANALYTICS_STATS_PATH = '/api/stats'
export const SITE_ANALYTICS_PAGE_PATH = '/stats'

export type SiteAnalyticsEnv = {
  SITE_ANALYTICS?: AnalyticsEngineDataset
  OAUTH_KV: KVNamespace
  /** Account that owns the dataset; the SQL API is per account. */
  ANALYTICS_ACCOUNT_ID?: string
  /** Cloudflare API token with Account Analytics: Read. */
  ANALYTICS_API_TOKEN?: string
  /** Shared key the /stats page sends as a bearer token. */
  ANALYTICS_READ_KEY?: string
}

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

/** Plausible's screen-size buckets. */
export function deviceClass(width: number | null): string {
  if (width == null) return 'Unknown'
  if (width < 576) return 'Mobile'
  if (width < 992) return 'Tablet'
  if (width < 1440) return 'Laptop'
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

/** utm_source (or ref/source) first, then the external referrer host; '' is direct. */
export function trafficSource(url: URL, referrer: string | null): string {
  for (const param of SOURCE_PARAMS) {
    const value = url.searchParams.get(param)?.trim().toLowerCase()
    if (value) return value.slice(0, 96)
  }
  if (!referrer) return ''
  let host: string
  try {
    host = new URL(referrer).hostname.toLowerCase()
  } catch {
    return ''
  }
  if (!host || isSiteAnalyticsHost(host) || host === url.hostname) return ''
  return host.replace(/^www\./, '').slice(0, 96)
}

export function pagePath(url: URL): string {
  const path = url.pathname.length > 1 ? url.pathname.replace(/\/+$/, '') : url.pathname
  return (path || '/').slice(0, 512)
}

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
      path: pagePath(payload.url),
      source: trafficSource(payload.url, payload.referrer),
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

export const SITE_ANALYTICS_PERIODS = {
  '24h': { since: "INTERVAL '24' HOUR", bucket: "INTERVAL '1' HOUR" },
  '7d': { since: "INTERVAL '7' DAY", bucket: "INTERVAL '1' DAY" },
  '30d': { since: "INTERVAL '30' DAY", bucket: "INTERVAL '1' DAY" },
  '90d': { since: "INTERVAL '90' DAY", bucket: "INTERVAL '1' DAY" },
} as const

export type SiteAnalyticsPeriod = keyof typeof SITE_ANALYTICS_PERIODS

const BREAKDOWNS = {
  pages: { column: 'blob3', event: 'pageview', limit: 100 },
  sources: { column: 'blob4', event: 'pageview', limit: 50 },
  countries: { column: 'blob5', event: 'pageview', limit: 50 },
  devices: { column: 'blob6', event: 'pageview', limit: 10 },
  browsers: { column: 'blob7', event: 'pageview', limit: 10 },
  os: { column: 'blob8', event: 'pageview', limit: 10 },
  hosts: { column: 'blob2', event: 'pageview', limit: 10 },
  outbound: { column: 'blob10', event: 'outbound', limit: 100 },
  notFound: { column: 'blob10', event: '404', limit: 100 },
} as const

export type SiteAnalyticsBreakdown = keyof typeof BREAKDOWNS

/**
 * SQL for one dashboard load. Every interpolated value comes from the constant tables above or
 * the host allowlist, so nothing from the query string reaches the SQL text.
 */
export function siteAnalyticsQueries(period: SiteAnalyticsPeriod, host: SiteAnalyticsHost | null) {
  const { since, bucket } = SITE_ANALYTICS_PERIODS[period]
  const scope = `timestamp > NOW() - ${since}${host ? ` AND index1 = '${host}'` : ''}`
  const from = `FROM ${SITE_ANALYTICS_DATASET}`
  const counts = 'SUM(_sample_interval) AS views, COUNT(DISTINCT blob9) AS visitors'
  const queries: Record<string, string> = {
    totals: `SELECT ${counts} ${from} WHERE blob1 = 'pageview' AND ${scope}`,
    live: `SELECT COUNT(DISTINCT blob9) AS visitors ${from} WHERE timestamp > NOW() - INTERVAL '5' MINUTE${host ? ` AND index1 = '${host}'` : ''}`,
    series: `SELECT toStartOfInterval(timestamp, ${bucket}) AS t, ${counts} ${from} WHERE blob1 = 'pageview' AND ${scope} GROUP BY t ORDER BY t`,
  }
  for (const [name, { column, event, limit }] of Object.entries(BREAKDOWNS)) {
    queries[name] =
      `SELECT ${column} AS label, ${counts} ${from} WHERE blob1 = '${event}' AND ${scope} GROUP BY label ORDER BY visitors DESC, views DESC LIMIT ${limit}`
  }
  return queries
}

type Row = Record<string, string | number | null>

async function runQuery(env: Required<SiteAnalyticsEnv>, sql: string): Promise<Row[]> {
  const response = await fetch(
    `https://api.cloudflare.com/client/v4/accounts/${env.ANALYTICS_ACCOUNT_ID}/analytics_engine/sql`,
    { method: 'POST', headers: { Authorization: `Bearer ${env.ANALYTICS_API_TOKEN}` }, body: sql },
  )
  if (!response.ok) {
    throw new Error(`analytics engine ${response.status}: ${(await response.text()).slice(0, 200)}`)
  }
  const result = (await response.json()) as { data?: Row[] }
  return result.data ?? []
}

const numeric = (value: unknown) => {
  const number = Number(value)
  return Number.isFinite(number) ? number : 0
}

export type SiteAnalyticsRow = { key: string; views: number; visitors: number }

export type SiteAnalyticsStats = {
  period: SiteAnalyticsPeriod
  host: SiteAnalyticsHost | null
  generatedAt: string
  totals: { views: number; visitors: number; live: number }
  series: { t: string; views: number; visitors: number }[]
} & Record<SiteAnalyticsBreakdown, SiteAnalyticsRow[]>

async function mapLimited<T, R>(items: T[], limit: number, fn: (item: T) => Promise<R>) {
  const results: R[] = []
  let next = 0
  const worker = async () => {
    while (next < items.length) {
      const index = next++
      results[index] = await fn(items[index])
    }
  }
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker))
  return results
}

function timingSafeEqual(a: string, b: string): boolean {
  const left = new TextEncoder().encode(a)
  const right = new TextEncoder().encode(b)
  let diff = left.length ^ right.length
  for (let i = 0; i < Math.max(left.length, right.length); i++) {
    diff |= (left[i] ?? 0) ^ (right[i] ?? 0)
  }
  return diff === 0
}

export function isSiteAnalyticsPeriod(value: string | null): value is SiteAnalyticsPeriod {
  return value != null && Object.hasOwn(SITE_ANALYTICS_PERIODS, value)
}

export async function handleSiteAnalyticsStats(
  request: Request,
  env: SiteAnalyticsEnv,
): Promise<Response> {
  if (request.method !== 'GET') {
    return new Response('method not allowed', {
      status: 405,
      headers: { ...noStore, Allow: 'GET' },
    })
  }
  const json = (body: unknown, status = 200) =>
    new Response(JSON.stringify(body), {
      status,
      headers: { ...noStore, 'Content-Type': 'application/json; charset=utf-8' },
    })
  if (!env.ANALYTICS_READ_KEY || !env.ANALYTICS_ACCOUNT_ID || !env.ANALYTICS_API_TOKEN) {
    return json({ error: 'stats are not configured' }, 503)
  }
  const supplied = request.headers.get('Authorization')?.replace(/^Bearer\s+/i, '') ?? ''
  if (!timingSafeEqual(supplied, env.ANALYTICS_READ_KEY))
    return json({ error: 'unauthorized' }, 401)

  const url = new URL(request.url)
  const periodParam = url.searchParams.get('period')
  const period: SiteAnalyticsPeriod = isSiteAnalyticsPeriod(periodParam) ? periodParam : '30d'
  const hostParam = url.searchParams.get('host') ?? ''
  const host = isSiteAnalyticsHost(hostParam) ? hostParam : null
  const queries = Object.entries(siteAnalyticsQueries(period, host))
  let results: Row[][]
  try {
    results = await mapLimited(queries, 4, ([, sql]) =>
      runQuery(env as Required<SiteAnalyticsEnv>, sql),
    )
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : 'query failed' }, 502)
  }
  const byName = Object.fromEntries(queries.map(([name], index) => [name, results[index]]))
  const rows = (name: string): SiteAnalyticsRow[] =>
    (byName[name] ?? []).map(row => ({
      key: String(row.label ?? ''),
      views: numeric(row.views),
      visitors: numeric(row.visitors),
    }))
  const totals = byName.totals?.[0] ?? {}
  const stats: SiteAnalyticsStats = {
    period,
    host,
    generatedAt: new Date().toISOString(),
    totals: {
      views: numeric(totals.views),
      visitors: numeric(totals.visitors),
      live: numeric(byName.live?.[0]?.visitors),
    },
    series: (byName.series ?? []).map(row => ({
      t: String(row.t ?? ''),
      views: numeric(row.views),
      visitors: numeric(row.visitors),
    })),
    pages: rows('pages'),
    sources: rows('sources'),
    countries: rows('countries'),
    devices: rows('devices'),
    browsers: rows('browsers'),
    os: rows('os'),
    hosts: rows('hosts'),
    outbound: rows('outbound'),
    notFound: rows('notFound'),
  }
  return json(stats)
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
      const nonce = hex(crypto.getRandomValues(new Uint8Array(16)))
      return new Response(
        request.method === 'HEAD' ? null : siteAnalyticsPageHtml(nonce, SITE_ANALYTICS_HOSTS),
        {
          headers: {
            ...noStore,
            'Content-Type': 'text/html; charset=utf-8',
            'Content-Security-Policy': `default-src 'none'; script-src 'nonce-${nonce}'; style-src 'nonce-${nonce}'; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`,
            'X-Robots-Tag': 'noindex, nofollow',
            'Referrer-Policy': 'no-referrer',
          },
        },
      )
    }
    default:
      return null
  }
}
