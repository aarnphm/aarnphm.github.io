import type { SiteAnalyticsEnv } from './env'
import {
  isSiteAnalyticsHost,
  isSiteAnalyticsPeriod,
  shiftDay,
  type SiteAnalyticsCounts,
  type SiteAnalyticsHost,
  type SiteAnalyticsPeriod,
  type SiteAnalyticsPoint,
  type SiteAnalyticsStats,
} from '../../quartz/util/site-analytics'
import { hasEngineCredentials, readEngine, type EngineStats } from './engine'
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
const ranked = (breakdowns: EngineStats['breakdowns']) =>
  Object.fromEntries(
    Object.entries(breakdowns).map(([name, rows]) => [
      name,
      rows
        .sort((a, b) => (b.visitors ?? 0) - (a.visitors ?? 0) || b.views - a.views)
        .slice(0, ROW_LIMIT),
    ]),
  ) as EngineStats['breakdowns']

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

export async function readSiteStats(
  env: SiteAnalyticsEnv & { ANALYTICS_ACCOUNT_ID: string; ANALYTICS_API_TOKEN: string },
  period: SiteAnalyticsPeriod,
  host: SiteAnalyticsHost | null,
  now = new Date(),
): Promise<SiteAnalyticsStats> {
  const { days, bucket } = PERIODS[period]
  if (bucket === 'hour') {
    const { live, totals, series, breakdowns } = await readEngine(env, null, host)
    return { period, host, bucket, totals: { ...totals, live }, series, ...ranked(breakdowns) }
  }
  const db = env.SITE_ANALYTICS_HISTORY
  const today = now.toISOString().slice(0, 10)
  const since = days ? shiftDay(today, 1 - days) : '0000-01-01'
  const through = db ? await rolledThrough(db) : null
  // The engine holds three months at most, so an open start reads all it has.
  const oldest = shiftDay(today, -90)
  const unstored = through ? shiftDay(through, 1) : oldest
  const recent = await readEngine(env, since > unstored ? since : unstored, host)
  const stored = db ? await readHistory(db, host ?? 'all', since, recent.breakdowns) : null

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
  const period = searchParams.get('period')
  const host = searchParams.get('host') ?? ''
  try {
    return json(
      await readSiteStats(
        env,
        isSiteAnalyticsPeriod(period) ? period : '30d',
        isSiteAnalyticsHost(host) ? host : null,
      ),
    )
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : 'query failed' }, 502)
  }
}
