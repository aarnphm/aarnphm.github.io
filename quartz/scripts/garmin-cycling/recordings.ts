import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { isDeepStrictEqual } from 'node:util'
import type { ActivityBridgeWahooActivity } from '../../plugins/stores/activity-bridge'
import type { StravaRawCache } from '../../plugins/stores/strava'
import type { Ride } from './plan'
import { parseWahooCache, type WahooCache } from '../../plugins/stores/wahoo'
import { fetchWahooActivityFit } from '../../util/activity-source-file'
import { stravaActivityTcx, timedStravaStreamsFromCache } from '../../util/strava-tcx'
import {
  isWahooOriginatedSummary,
  wahooCloudClientFromEnv,
  type WahooCloudClient,
} from '../../util/wahoo-cloud'
import { decodeWahooFit, wahooFitSha256 } from '../../util/wahoo-fit'
import { WAHOO_CACHE_FILE } from '../sync-wahoo'

export interface Recording extends Ride {
  title: string
  filename: string
  bytes: Uint8Array
  sha256: string
  distanceM: number | null
}

async function cyclingFit(
  source: ActivityBridgeWahooActivity,
  client: WahooCloudClient,
  cache: () => Promise<WahooCache>,
) {
  try {
    return await fetchWahooActivityFit(source, client)
  } catch (error) {
    if (
      !(error instanceof Error) ||
      !/^Wahoo FIT (SHA-256 changed|download failed: (403|404))/.test(error.message)
    )
      throw error
    // Older Wahoo downloads can be regenerated. Re-resolve the native summary and
    // require the original device, start and every cached stream before using new bytes.
    const summary = await client.getWorkoutSummary(source.workoutId)
    if (!summary?.fileUrl || summary.manual || !isWahooOriginatedSummary(summary)) throw error
    const bytes = await client.downloadFit(summary.fileUrl)
    const sha256 = wahooFitSha256(bytes)
    if (sha256 !== source.fitSha256) {
      const previous = await cache()
      const activity = previous.activities[source.id]
      const streams = previous.streams[source.id]
      const fit = decodeWahooFit(bytes)
      if (
        !activity ||
        activity.summary.id !== summary.id ||
        activity.sourceFile.sha256 !== source.fitSha256 ||
        activity.startDate !== fit.startDate ||
        activity.sourceDevice !== fit.sourceDevice ||
        !streams ||
        !isDeepStrictEqual(streams, fit.streams)
      )
        throw error
    }
    return { bytes, sha256, filename: `wahoo-${source.workoutId}.fit` }
  }
}

export async function prepareRecordings(
  plans: Ride[],
  cache: StravaRawCache,
): Promise<Recording[]> {
  const client = plans.some(p => p.wahoo) ? await wahooCloudClientFromEnv() : null
  let previous: WahooCache | undefined
  const wahooCache = async () =>
    (previous ??= parseWahooCache(JSON.parse(await readFile(WAHOO_CACHE_FILE, 'utf8'))))
  const files: Recording[] = []
  for (const plan of plans) {
    const { wahoo, strava } = plan
    const title = (strava?.name.trim() || wahoo?.name.trim() || 'Cycling').replace(/\s+/g, ' ')
    if (wahoo && client) {
      const file = await cyclingFit(wahoo, client, wahooCache)
      const fit = decodeWahooFit(file.bytes)
      if (fit.sport !== 'cycling' || Date.parse(fit.startDate) !== Date.parse(wahoo.startDate))
        throw new Error(`Wahoo FIT does not match cycling source ${wahoo.id}`)
      files.push({ ...plan, ...file, title, distanceM: fit.distanceM })
    } else if (strava) {
      const raw = cache.streams?.[strava.id]
      if (!raw?.time || raw.time.length < 2) {
        console.warn(`[cycling] deferred Strava ${strava.id}: no timed samples`)
        continue
      }
      const streams = timedStravaStreamsFromCache(raw)
      if (!strava.deviceWatts) streams.watts = []
      const bytes = Buffer.from(stravaActivityTcx(strava, streams, 'bike'))
      files.push({
        ...plan,
        title,
        filename: `strava-${strava.id}.tcx`,
        bytes,
        sha256: createHash('sha256').update(bytes).digest('hex'),
        distanceM: strava.distance,
      })
    }
  }
  return files
}
