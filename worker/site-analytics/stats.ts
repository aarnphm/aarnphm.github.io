import type { SiteAnalyticsEnv } from './env'
import {
  isSiteAnalyticsHost,
  isSiteAnalyticsPeriod,
  shiftDay,
  SITE_ANALYTICS_BREAKDOWNS,
  type SiteAnalyticsCounts,
  type SiteAnalyticsHost,
  type SiteAnalyticsLists,
  type SiteAnalyticsPeriod,
  type SiteAnalyticsPoint,
  type SiteAnalyticsStats,
} from '../../quartz/util/site-analytics'
import { hasEngineCredentials, readEngine, readEngineLists } from './engine'
import { readHistory, rolledThrough, ROW_LIMIT } from './history'

type Bucket = SiteAnalyticsStats['bucket']

/** `days` counts back from today, today included; null is everything. */
const PERIODS: Record<SiteAnalyticsPeriod, { days: number | null; bucket: Bucket }> = {
  '24h': { days: 1, bucket: 'hour' },
  '7d': { days: 7, bucket: 'day' },
  '30d': { days: 30, bucket: 'day' },
  '90d': { days: 90, bucket: 'day' },
  '12mo': { days: 365, bucket: 'week' },
  all: { days: null, bucket: 'month' },
}

const add = (a: SiteAnalyticsCounts, b: SiteAnalyticsCounts): SiteAnalyticsCounts => ({
  views: a.views + b.views,
  visitors: a.visitors == null || b.visitors == null ? null : a.visitors + b.visitors,
})
const NONE: SiteAnalyticsCounts = { views: 0, visitors: 0 }

/** The order and limit `readHistory` applies in SQL, for rows that come from the engine alone. */
const ranked = (lists: SiteAnalyticsLists) =>
  Object.fromEntries(
    Object.entries(lists).map(([name, rows]) => [
      name,
      rows
        .sort((a, b) => (b.visitors ?? 0) - (a.visitors ?? 0) || b.views - a.views)
        .slice(0, ROW_LIMIT),
    ]),
  ) as SiteAnalyticsLists

const EMPTY_LISTS = Object.fromEntries(
  SITE_ANALYTICS_BREAKDOWNS.map(name => [name, []]),
) as unknown as SiteAnalyticsLists

function bucketStart(day: string, bucket: Bucket): string {
  if (bucket === 'month') return `${day.slice(0, 7)}-01`
  if (bucket === 'week') {
    return shiftDay(day, -((new Date(`${day}T00:00:00Z`).getUTCDay() + 6) % 7))
  }
  return day
}

/** One point per bucket from the first day through today; a day without rows counts as zero. */
function fillSeries(
  days: Map<string, SiteAnalyticsCounts>,
  first: string,
  today: string,
  bucket: Bucket,
): SiteAnalyticsPoint[] {
  const points = new Map<string, SiteAnalyticsCounts>()
  for (let day = first; day <= today; day = shiftDay(day, 1)) {
    const t = bucketStart(day, bucket)
    points.set(t, add(points.get(t) ?? NONE, days.get(day) ?? NONE))
  }
  return [...points].map(([t, counts]) => ({ t, ...counts }))
}

const HOUR_MS = 3_600_000
const hourOf = (time: number) =>
  `${new Date(time).toISOString().slice(0, 13).replace('T', ' ')}:00:00`
const midnight = (day: string) => `${day} 00:00:00`

/** The engine returns no row for an hour without events. */
function fillHours(points: SiteAnalyticsPoint[], now: Date): SiteAnalyticsPoint[] {
  const counted = new Map(points.map(point => [point.t, point]))
  return Array.from({ length: 25 }, (_, index) => {
    const t = hourOf(now.getTime() - (24 - index) * HOUR_MS)
    return counted.get(t) ?? { t, ...NONE }
  })
}

type ReadyEnv = SiteAnalyticsEnv & { ANALYTICS_ACCOUNT_ID: string; ANALYTICS_API_TOKEN: string }

/** The first day that is only in the engine, which holds three months at most. */
async function firstUnstored(db: D1Database | undefined, today: string): Promise<string> {
  const through = db ? await rolledThrough(db) : null
  return through ? shiftDay(through, 1) : shiftDay(today, -90)
}

const later = (a: string, b: string) => (a > b ? a : b)

/** The day after the last one of the bucket that starts at `day`. */
function bucketEnd(day: string, bucket: Bucket): string {
  if (bucket === 'month') return bucketStart(shiftDay(day, 32), bucket)
  return shiftDay(day, bucket === 'week' ? 7 : 1)
}

/** Whether `at` is the start of a bucket, as the series of `period` names it. */
function isBucket(at: string, period: SiteAnalyticsPeriod): boolean {
  const { bucket } = PERIODS[period]
  const time = Date.parse(`${at.replace(' ', 'T')}${bucket === 'hour' ? 'Z' : 'T00:00:00Z'}`)
  if (Number.isNaN(time)) return false
  if (bucket === 'hour') return hourOf(time) === at
  const day = new Date(time).toISOString().slice(0, 10)
  return day === at && bucketStart(day, bucket) === at
}

/** The lists for one bar of the chart. */
export async function readBucketLists(
  env: ReadyEnv,
  period: SiteAnalyticsPeriod,
  host: SiteAnalyticsHost | null,
  at: string,
  now = new Date(),
): Promise<SiteAnalyticsLists> {
  const { days, bucket } = PERIODS[period]
  if (bucket === 'hour') {
    const to = hourOf(Date.parse(`${at.replace(' ', 'T')}Z`) + HOUR_MS)
    return ranked(await readEngineLists(env, { from: at, to }, host))
  }
  const db = env.SITE_ANALYTICS_HISTORY
  const today = now.toISOString().slice(0, 10)
  const from = days ? later(at, shiftDay(today, 1 - days)) : at
  const to = bucketEnd(at, bucket)
  const unstored = await firstUnstored(db, today)
  const recent =
    to > unstored
      ? await readEngineLists(
          env,
          { from: midnight(later(from, unstored)), to: midnight(to) },
          host,
        )
      : EMPTY_LISTS
  if (!db) return ranked(recent)
  return (await readHistory(db, host ?? 'all', from, to, recent)).breakdowns
}

export async function readSiteStats(
  env: ReadyEnv,
  period: SiteAnalyticsPeriod,
  host: SiteAnalyticsHost | null,
  now = new Date(),
): Promise<SiteAnalyticsStats> {
  const { days, bucket } = PERIODS[period]
  if (bucket === 'hour') {
    const { live, totals, series, breakdowns } = await readEngine(env, null, host)
    return {
      period,
      host,
      bucket,
      totals: { ...totals, live },
      series: fillHours(series, now),
      ...ranked(breakdowns),
    }
  }
  const db = env.SITE_ANALYTICS_HISTORY
  const today = now.toISOString().slice(0, 10)
  const since = days ? shiftDay(today, 1 - days) : '0000-01-01'
  const unstored = await firstUnstored(db, today)
  const recent = await readEngine(env, { from: midnight(later(since, unstored)) }, host)
  const stored = db
    ? await readHistory(db, host ?? 'all', since, shiftDay(today, 1), recent.breakdowns)
    : null

  const byDay = new Map<string, SiteAnalyticsCounts>()
  for (const { day, views, visitors } of [
    ...(stored?.series ?? []),
    ...recent.series.map(({ t, ...counts }) => ({ day: t.slice(0, 10), ...counts })),
  ]) {
    byDay.set(day, add(byDay.get(day) ?? NONE, { views, visitors }))
  }
  const first = days ? since : ([...byDay.keys()].sort()[0] ?? today)
  const totals = [...byDay.values()].reduce(add, NONE)
  const breakdowns = stored?.breakdowns ?? ranked(recent.breakdowns)
  return {
    period,
    host,
    bucket,
    totals: { ...totals, live: recent.live },
    series: fillSeries(byDay, first, today, bucket),
    ...breakdowns,
    ...(host ? { hosts: [{ key: host, ...totals }] } : {}),
  }
}

function sameSecret(a: string, b: string): boolean {
  const left = new TextEncoder().encode(a)
  const right = new TextEncoder().encode(b)
  let diff = left.length ^ right.length
  for (let i = 0; i < Math.max(left.length, right.length); i++) {
    diff |= (left[i] ?? 0) ^ (right[i] ?? 0)
  }
  return diff === 0
}

export async function handleSiteAnalyticsStats(
  request: Request,
  env: SiteAnalyticsEnv,
): Promise<Response> {
  const json = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
    Response.json(body, { status, headers: { 'Cache-Control': 'no-store', ...headers } })
  if (request.method !== 'GET') return json({ error: 'method not allowed' }, 405, { Allow: 'GET' })
  if (!env.ANALYTICS_READ_KEY || !hasEngineCredentials(env)) {
    return json({ error: 'stats are not configured' }, 503)
  }
  const supplied = request.headers.get('Authorization')?.replace(/^Bearer\s+/i, '') ?? ''
  if (!sameSecret(supplied, env.ANALYTICS_READ_KEY)) return json({ error: 'unauthorized' }, 401)

  const { searchParams } = new URL(request.url)
  const wanted = searchParams.get('period')
  const period = isSiteAnalyticsPeriod(wanted) ? wanted : '30d'
  const named = searchParams.get('host') ?? ''
  const host = isSiteAnalyticsHost(named) ? named : null
  const at = searchParams.get('at')
  if (at !== null && !isBucket(at, period)) return json({ error: 'unknown date' }, 400)
  try {
    return json(
      at === null
        ? await readSiteStats(env, period, host)
        : await readBucketLists(env, period, host, at),
    )
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : 'query failed' }, 502)
  }
}
