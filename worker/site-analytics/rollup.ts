import type { SiteAnalyticsEnv } from './env'
import { shiftDay } from '../../quartz/util/site-analytics'
import { hasEngineCredentials, readEngineDays } from './engine'
import { rolledThrough, writeRollup } from './history'

/** Analytics Engine keeps three months; stop short of it so a day is never re-read half expired. */
const RETAINED_DAYS = 85
/** Days read again on each run, for events that reached the engine late. */
const REREAD_DAYS = 2

/** Copies the finished UTC days into D1. Safe to repeat; a missed night is caught up by the next. */
export async function rollUpSiteAnalytics(env: SiteAnalyticsEnv, now: Date): Promise<void> {
  if (!env.SITE_ANALYTICS_HISTORY || !hasEngineCredentials(env)) return
  const today = now.toISOString().slice(0, 10)
  const oldest = shiftDay(today, -RETAINED_DAYS)
  const through = await rolledThrough(env.SITE_ANALYTICS_HISTORY)
  const resume = through ? shiftDay(through, 1 - REREAD_DAYS) : oldest
  const rows = await readEngineDays(env, resume > oldest ? resume : oldest, today)
  await writeRollup(env.SITE_ANALYTICS_HISTORY, rows, shiftDay(today, -1))
}
