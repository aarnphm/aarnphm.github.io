import type {
  SiteAnalyticsBreakdown,
  SiteAnalyticsHost,
  SiteAnalyticsLists,
  SiteAnalyticsRow,
} from '../../quartz/util/site-analytics'
import type { SiteAnalyticsEnv } from './env'

/** Reads the raw events back from Workers Analytics Engine through its SQL API. */

export const SITE_ANALYTICS_DATASET = 'site_analytics'

const COUNTS = 'SUM(_sample_interval) AS views, COUNT(DISTINCT blob9) AS visitors'

const BREAKDOWNS: Record<SiteAnalyticsBreakdown, { column: string; event: string }> = {
  pages: { column: 'blob3', event: 'pageview' },
  sources: { column: 'blob4', event: 'pageview' },
  countries: { column: 'blob5', event: 'pageview' },
  devices: { column: 'blob6', event: 'pageview' },
  browsers: { column: 'blob7', event: 'pageview' },
  os: { column: 'blob8', event: 'pageview' },
  hosts: { column: 'blob2', event: 'pageview' },
  outbound: { column: 'blob10', event: 'outbound' },
  notFound: { column: 'blob10', event: '404' },
}

type EngineRow = Record<string, string | number | null>
type EngineCredentials = { ANALYTICS_ACCOUNT_ID: string; ANALYTICS_API_TOKEN: string }

export function hasEngineCredentials(
  env: SiteAnalyticsEnv,
): env is SiteAnalyticsEnv & EngineCredentials {
  return Boolean(env.ANALYTICS_ACCOUNT_ID && env.ANALYTICS_API_TOKEN)
}

const number = (value: unknown) => Number(value) || 0

async function query(env: EngineCredentials, sql: string): Promise<EngineRow[]> {
  const response = await fetch(
    `https://api.cloudflare.com/client/v4/accounts/${env.ANALYTICS_ACCOUNT_ID}/analytics_engine/sql`,
    { method: 'POST', headers: { Authorization: `Bearer ${env.ANALYTICS_API_TOKEN}` }, body: sql },
  )
  if (!response.ok) {
    throw new Error(`analytics engine ${response.status}: ${(await response.text()).slice(0, 200)}`)
  }
  const result = (await response.json()) as { data?: EngineRow[] }
  return result.data ?? []
}

async function queryAll<K extends string>(
  env: EngineCredentials,
  queries: Record<K, string>,
): Promise<Record<K, EngineRow[]>> {
  const entries = Object.entries(queries) as [K, string][]
  const results = {} as Record<K, EngineRow[]>
  const next = async (): Promise<void> => {
    for (let entry = entries.shift(); entry; entry = entries.shift()) {
      results[entry[0]] = await query(env, entry[1])
    }
  }
  await Promise.all([next(), next(), next(), next()])
  return results
}

/** Events before 2026-12-30 split off a Laptop class that Plausible, and now the collector, call Desktop. */
export function foldLabels(rows: SiteAnalyticsRow[]): SiteAnalyticsRow[] {
  const folded = new Map<string, SiteAnalyticsRow>()
  for (const row of rows) {
    const key = row.key === 'Laptop' ? 'Desktop' : row.key
    const seen = folded.get(key)
    if (seen) {
      seen.views += row.views
      seen.visitors = (seen.visitors ?? 0) + (row.visitors ?? 0)
    } else folded.set(key, { ...row, key })
  }
  return [...folded.values()]
}

const labelled = (rows: EngineRow[]): SiteAnalyticsRow[] =>
  foldLabels(
    rows.map(row => ({
      key: String(row.label ?? ''),
      views: number(row.views),
      visitors: number(row.visitors),
    })),
  )

export type EngineStats = {
  live: number
  totals: { views: number; visitors: number }
  series: { t: string; views: number; visitors: number }[]
  breakdowns: SiteAnalyticsLists
}

/** `YYYY-MM-DD HH:MM:SS`, UTC; `to` is excluded. Null is the last 24 hours. */
export type EngineRange = { from: string; to?: string } | null

const rangeSql = (range: EngineRange) =>
  range
    ? `timestamp >= toDateTime('${range.from}')${range.to ? ` AND timestamp < toDateTime('${range.to}')` : ''}`
    : "timestamp > NOW() - INTERVAL '24' HOUR"

const scopeSql = (host: SiteAnalyticsHost | null) => (host ? ` AND index1 = '${host}'` : '')

const listQueries = (where: string) =>
  Object.fromEntries(
    Object.entries(BREAKDOWNS).map(([name, { column, event }]) => [
      name,
      `SELECT ${column} AS label, ${COUNTS} FROM ${SITE_ANALYTICS_DATASET} WHERE blob1 = '${event}' AND ${where} GROUP BY label ORDER BY views DESC LIMIT 1000`,
    ]),
  ) as Record<SiteAnalyticsBreakdown, string>

const lists = (results: Record<SiteAnalyticsBreakdown, EngineRow[]>) =>
  Object.fromEntries(
    Object.entries(results).map(([name, rows]) => [name, labelled(rows)]),
  ) as SiteAnalyticsLists

/** The lists alone, for one bar of the chart. */
export async function readEngineLists(
  env: EngineCredentials,
  range: EngineRange,
  host: SiteAnalyticsHost | null,
): Promise<SiteAnalyticsLists> {
  return lists(await queryAll(env, listQueries(rangeSql(range) + scopeSql(host))))
}

/**
 * Counts by the hour for the last 24 hours, else by the day. Every value in the SQL is a constant,
 * a time the worker computed or checked, or an allowlisted host.
 */
export async function readEngine(
  env: EngineCredentials,
  range: EngineRange,
  host: SiteAnalyticsHost | null,
): Promise<EngineStats> {
  const from = `FROM ${SITE_ANALYTICS_DATASET} WHERE`
  const scope = scopeSql(host)
  const where = rangeSql(range) + scope
  const bucket = range ? "INTERVAL '1' DAY" : "INTERVAL '1' HOUR"
  const { live, totals, series, ...rows } = await queryAll(env, {
    live: `SELECT COUNT(DISTINCT blob9) AS visitors ${from} timestamp > NOW() - INTERVAL '5' MINUTE${scope}`,
    totals: `SELECT ${COUNTS} ${from} blob1 = 'pageview' AND ${where}`,
    series: `SELECT toStartOfInterval(timestamp, ${bucket}) AS t, ${COUNTS} ${from} blob1 = 'pageview' AND ${where} GROUP BY t ORDER BY t`,
    ...listQueries(where),
  })
  return {
    live: number(live[0]?.visitors),
    totals: { views: number(totals[0]?.views), visitors: number(totals[0]?.visitors) },
    series: series.map(row => ({
      t: String(row.t),
      views: number(row.views),
      visitors: number(row.visitors),
    })),
    breakdowns: lists(rows),
  }
}

export type DailyRow = SiteAnalyticsRow & { day: string; site: string; report: string }

/** Whole UTC days from `start` up to, not including, `end`, for the site as one and for each host. */
export async function readEngineDays(
  env: EngineCredentials,
  start: string,
  end: string,
): Promise<DailyRow[]> {
  const reports = Object.entries({ totals: { column: "''", event: 'pageview' }, ...BREAKDOWNS })
  const range = `timestamp >= toDateTime('${start} 00:00:00') AND timestamp < toDateTime('${end} 00:00:00')`
  const queries: Record<string, string> = {}
  for (const [report, { column, event }] of reports) {
    // A visitor who reads two hosts is one visitor of the site, so `all` can't be summed from hosts.
    for (const site of report === 'hosts' ? ['all'] : ['all', 'host']) {
      const fields = [
        "toStartOfInterval(timestamp, INTERVAL '1' DAY) AS t",
        ...(site === 'host' ? ['index1 AS site'] : []),
        ...(report === 'totals' ? [] : [`${column} AS label`]),
      ]
      const groups = fields.map(field => field.split(' AS ').at(-1)).join(', ')
      queries[`${report}:${site}`] =
        `SELECT ${fields.join(', ')}, ${COUNTS} FROM ${SITE_ANALYTICS_DATASET} WHERE blob1 = '${event}' AND ${range} GROUP BY ${groups} ORDER BY views DESC LIMIT 10000`
    }
  }
  const results = await queryAll(env, queries)
  return Object.entries(results).flatMap(([name, rows]) => {
    const report = name.split(':')[0]
    const groups = new Map<string, EngineRow[]>()
    for (const row of rows) {
      const key = `${String(row.t).slice(0, 10)} ${row.site ?? 'all'}`
      groups.set(key, [...(groups.get(key) ?? []), row])
    }
    return [...groups].flatMap(([key, group]) => {
      const [day, site] = key.split(' ')
      return labelled(group).map(row => ({ ...row, day, site, report }))
    })
  })
}
