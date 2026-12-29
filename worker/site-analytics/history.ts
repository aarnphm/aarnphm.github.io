import type { DailyRow } from './engine'
import {
  SITE_ANALYTICS_BREAKDOWNS,
  type SiteAnalyticsBreakdown,
  type SiteAnalyticsCounts,
  type SiteAnalyticsLists,
} from '../../quartz/util/site-analytics'

/**
 * Daily counts in D1 (`migrations/site-analytics`), one row per day, site, report and label.
 * `site` is a hostname or `all`; `origin` is `plausible` for the import and `rollup` for the days
 * copied from Analytics Engine, so either can be replaced alone. On the day of the switch both
 * hold their part of the day and add up.
 */

const ROLLED_THROUGH = 'rolled-through'
const ROWS_PER_STATEMENT = 1000
/** Rows a list on /stats can scroll through. */
export const ROW_LIMIT = 100

const COUNTS =
  'SUM(views) AS views, CASE WHEN SUM(visitors IS NULL) > 0 THEN NULL ELSE SUM(visitors) END AS visitors'

/** The last UTC day copied from Analytics Engine; later days are only there. */
export async function rolledThrough(db: D1Database): Promise<string | null> {
  return db
    .prepare('SELECT value FROM site_analytics_state WHERE key = ?')
    .bind(ROLLED_THROUGH)
    .first<string>('value')
}

export type HistoryStats = {
  series: (SiteAnalyticsCounts & { day: string })[]
  breakdowns: SiteAnalyticsLists
}

/** Sums the stored days from `since` up to, not including, `before`, with the not yet stored `recent` rows added before the limit. */
export async function readHistory(
  db: D1Database,
  site: string,
  since: string,
  before: string,
  recent: SiteAnalyticsLists,
): Promise<HistoryStats> {
  const breakdown = (report: SiteAnalyticsBreakdown) =>
    db
      .prepare(
        `SELECT label AS key, ${COUNTS} FROM (
           SELECT label, views, visitors FROM site_analytics_daily WHERE site = ?1 AND report = ?2 AND day >= ?3 AND day < ?4
           UNION ALL
           SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]'), json_extract(value, '$[2]') FROM json_each(?5)
         ) GROUP BY label ORDER BY ${report === 'hosts' ? '' : 'visitors DESC, '}views DESC, label LIMIT ${ROW_LIMIT}`,
      )
      .bind(
        site,
        report,
        since,
        before,
        JSON.stringify(recent[report].map(row => [row.key, row.views, row.visitors])),
      )
  const [series, ...rows] = await db.batch<Record<string, unknown>>([
    db
      .prepare(
        `SELECT day, ${COUNTS} FROM site_analytics_daily WHERE site = ? AND report = 'totals' AND day >= ? AND day < ? GROUP BY day ORDER BY day`,
      )
      .bind(site, since, before),
    ...SITE_ANALYTICS_BREAKDOWNS.map(breakdown),
  ])
  return {
    series: series.results as HistoryStats['series'],
    breakdowns: Object.fromEntries(
      SITE_ANALYTICS_BREAKDOWNS.map((name, index) => [name, rows[index].results]),
    ) as HistoryStats['breakdowns'],
  }
}

/** Replaces the rolled up days that `rows` cover and moves the marker, in one transaction. */
export async function writeRollup(
  db: D1Database,
  rows: DailyRow[],
  through: string,
): Promise<void> {
  // A day the engine returned nothing for keeps its stored rows.
  const days = [...new Set(rows.map(row => row.day))]
  const statements = [
    db
      .prepare(
        `DELETE FROM site_analytics_daily WHERE origin = 'rollup' AND day IN (SELECT value FROM json_each(?))`,
      )
      .bind(JSON.stringify(days)),
  ]
  for (let start = 0; start < rows.length; start += ROWS_PER_STATEMENT) {
    const values = rows
      .slice(start, start + ROWS_PER_STATEMENT)
      .map(row => [row.day, row.site, row.report, row.key, row.views, row.visitors])
    statements.push(
      db
        .prepare(
          `INSERT INTO site_analytics_daily (day, site, report, label, origin, views, visitors)
           SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]'), json_extract(value, '$[2]'),
             json_extract(value, '$[3]'), 'rollup', json_extract(value, '$[4]'), json_extract(value, '$[5]')
           FROM json_each(?)`,
        )
        .bind(JSON.stringify(values)),
    )
  }
  statements.push(
    db
      .prepare('INSERT OR REPLACE INTO site_analytics_state (key, value) VALUES (?, ?)')
      .bind(ROLLED_THROUGH, through),
  )
  await db.batch(statements)
}
