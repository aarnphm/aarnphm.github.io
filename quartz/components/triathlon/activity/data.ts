import type { StravaActivityDetail } from '../../../plugins/stores/strava'
import type { DetailCtx } from '../../../util/triathlon-card'
import {
  hydrateStravaMapPayload,
  isStravaDetailShardPath,
  STRAVA_DETAIL_INDEX_KIND,
  type StravaDetailIndex,
  type StravaDetailPayload,
} from '../../../util/strava-detail'
import { isTriathlonDailyAnalytics } from '../../../util/triathlon-day-analytics'
import { isRecord } from '../../../util/type-guards'
import { createNavigationResource } from '../runtime/data'
import { isActivityDetail } from './data/detail'
export { isActivityDetail } from './data/detail'

export type DetailPayload = StravaDetailPayload

const isDetailIndex = (value: unknown): value is StravaDetailIndex =>
  isRecord(value) &&
  value.kind === STRAVA_DETAIL_INDEX_KIND &&
  Array.isArray(value.shards) &&
  value.shards.every(isStravaDetailShardPath) &&
  isRecord(value.health) &&
  (value.recentLocation === undefined || typeof value.recentLocation === 'string') &&
  (value.dailyAnalytics === undefined || isTriathlonDailyAnalytics(value.dailyAnalytics))

const readIndex = async (response: Response) => {
  const index: unknown = await response.json()
  if (!isDetailIndex(index)) throw new Error('invalid Strava detail index')
  return { baseUrl: response.url, index }
}

const readShard = async (response: Response): Promise<Record<string, unknown>> => {
  const shard: unknown = await response.json()
  if (!isRecord(shard) || !isRecord(shard.details))
    throw new Error(`${response.url} is not a valid Strava detail shard`)
  return shard.details
}

const validatedDetails = (shard: Record<string, unknown>, date?: string) => {
  const details: Record<string, StravaActivityDetail> = {}
  for (const [id, detail] of Object.entries(shard)) {
    if (date !== undefined && (!isRecord(detail) || detail.date !== date)) continue
    if (!isActivityDetail(detail) || detail.id !== id)
      throw new Error(`invalid Strava detail ${id}`)
    details[id] = detail
  }
  return details
}

async function loadDetails(
  { baseUrl, index: value }: Awaited<ReturnType<typeof readIndex>>,
  loadShard: (url: string) => Promise<Record<string, StravaActivityDetail>>,
  date?: string,
): Promise<DetailPayload> {
  const paths =
    date === undefined
      ? value.shards
      : value.shards.filter(path => path.startsWith(`strava-detail/${date.slice(0, 7)}`))
  const shards = await Promise.all(paths.map(path => loadShard(new URL(path, baseUrl).href)))
  const details: Record<string, StravaActivityDetail> = {}
  for (const shard of shards)
    for (const [id, detail] of Object.entries(shard)) {
      if (details[id]) throw new Error(`duplicate Strava detail ${id}`)
      details[id] = detail
    }
  return {
    details,
    recentLocation: value.recentLocation,
    swimTrend: value.swimTrend,
    health: value.health,
    dailyAnalytics: value.dailyAnalytics,
    zones: value.zones,
    powerCurveRef: value.powerCurveRef,
    powerCurveYearRef: value.powerCurveYearRef,
    runPowerCurveRef: value.runPowerCurveRef,
    runPowerCurveYearRef: value.runPowerCurveYearRef,
    powerCurveYear: value.powerCurveYear,
    criticalPower: value.criticalPower,
    criticalPowerYear: value.criticalPowerYear,
    ftp: value.ftp,
    goalFtp: value.goalFtp,
    vt1Hr: value.vt1Hr,
    matchedRuns: value.matchedRuns,
    matchedRides: value.matchedRides,
  }
}

export async function readDetailPayload(
  response: Response,
  signal: AbortSignal,
): Promise<DetailPayload> {
  return loadDetails(await readIndex(response), async path => {
    const shard = await fetch(path, { signal })
    if (!shard.ok) throw new Error(`${path} returned ${shard.status}`)
    return validatedDetails(await readShard(shard))
  })
}

export const createDayDetailLoader = (signal: AbortSignal) => {
  const indices = createNavigationResource(signal, readIndex)
  const shards = new Map<string, Promise<Record<string, unknown> | null>>()
  return async (path: string, date: string): Promise<DetailPayload> => {
    const result = await indices.load(path)
    if (result.status !== 'ready') throw result.status === 'error' ? result.error : signal.reason
    return loadDetails(
      result.value,
      async url => {
        const shard = await warmActivityShard(url, signal, shards)
        try {
          if (!shard) throw new Error(`Unable to read ${url}`)
          return validatedDetails(shard, date)
        } catch (error) {
          shards.delete(url)
          throw error
        }
      },
      date,
    )
  }
}

export async function readMapPayload(response: Response): Promise<DetailPayload> {
  const value: unknown = await response.json()
  const payload = hydrateStravaMapPayload(value)
  if (!payload) throw new Error('invalid Strava map payload')
  return payload
}

export async function readDetailIndex(
  detailUrl: string,
  signal: AbortSignal,
): Promise<{ baseUrl: string; index: StravaDetailIndex } | null> {
  const response = await fetch(detailUrl, { signal })
  if (!response.ok) return null
  const value: unknown = await response.json()
  if (!isDetailIndex(value)) return null
  return { baseUrl: response.url || detailUrl, index: value }
}

export function parseActivityDetailFromShardMap(
  details: Record<string, unknown> | null | undefined,
  id: string,
): StravaActivityDetail | null {
  const candidate = details?.[id]
  if (!candidate || !isActivityDetail(candidate) || String(candidate.id) !== id) return null
  return candidate
}

export function warmActivityShard(
  shardUrl: string,
  signal: AbortSignal,
  shardCache: Map<string, Promise<Record<string, unknown> | null>>,
  resolvedShardCache?: Map<string, Record<string, unknown>>,
): Promise<Record<string, unknown> | null> {
  const resolved = resolvedShardCache?.get(shardUrl)
  if (resolved) return Promise.resolve(resolved)
  const cached = shardCache.get(shardUrl)
  if (cached) return cached
  const pending = fetch(shardUrl, { signal })
    .then(async response => {
      if (!response.ok) return null
      const details = await readShard(response)
      resolvedShardCache?.set(shardUrl, details)
      return details
    })
    .catch(() => {
      shardCache.delete(shardUrl)
      return null
    })
  shardCache.set(shardUrl, pending)
  return pending
}

export async function readActivityDetailFromShard(
  shardUrl: string,
  id: string,
  signal: AbortSignal,
  shardCache: Map<string, Promise<Record<string, unknown> | null>>,
  resolvedShardCache?: Map<string, Record<string, unknown>>,
): Promise<StravaActivityDetail | null> {
  const details = await warmActivityShard(shardUrl, signal, shardCache, resolvedShardCache)
  return parseActivityDetailFromShardMap(details, id)
}

export const detailContextFromPayload = (payload?: DetailPayload | null): DetailCtx => ({
  zones: payload?.zones ?? null,
  curveRef: payload?.powerCurveRef ?? [],
  curveYearRef: payload?.powerCurveYearRef ?? [],
  runCurveRef: payload?.runPowerCurveRef ?? [],
  runCurveYearRef: payload?.runPowerCurveYearRef ?? [],
  curveYear: payload?.powerCurveYear ?? null,
  criticalPower: payload?.criticalPower ?? null,
  criticalPowerYear: payload?.criticalPowerYear ?? null,
  ftp: payload?.ftp ?? null,
  goalFtp: payload?.goalFtp ?? null,
  vt1: payload?.vt1Hr ?? null,
})
