import type {
  PublicSurfaceCurrentCell,
  PublicSurfaceCurrentEstimate,
  SurfaceCurrentCell,
  SurfaceCurrentEstimate,
  SurfaceCurrentSample,
  SurfaceCurrentSource,
} from './types'
import { stravaId } from '../strava-id'
import { isRecord } from '../type-guards'

export const HOUR_MS = 3_600_000

export const MAX_SPEED_MPS = 10

export const MAX_SAMPLES = 512

export const MAX_CELLS = 32

/** A route point farther than this from its nearest SMOC sea cell gets no current. */
export const MAX_CELL_DISTANCE_M = 12_000

const SPATIAL_MODEL = {
  'noaa-loofs': 'containing-element',
  'copernicus-smoc': 'nearest-sea-cell',
} as const

export const numberIn = (value: unknown, min: number, max: number): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max

const nullableNumber = (value: unknown, min: number, max: number): value is number | null =>
  value === null || numberIn(value, min, max)

export const timestamp = (value: unknown): value is string =>
  typeof value === 'string' &&
  /^\d{4}-\d{2}-\d{2}T/.test(value) &&
  Number.isFinite(Date.parse(value))

export const direction = (u: number, v: number): number | null =>
  Math.hypot(u, v) <= 1e-12 ? null : ((Math.atan2(u, v) * 180) / Math.PI + 360) % 360

const hasOnlyKeys = (value: Record<string, unknown>, keys: readonly string[]): boolean =>
  Object.keys(value).every(key => keys.includes(key))

export function sourceUrlIsValid(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    /^https:\/\/(?:opendap\.co-ops\.nos\.noaa\.gov\/thredds\/dodsC\/NOAA\/LOOFS\/MODELS\/\d{4}\/\d{2}\/\d{2}|www\.ncei\.noaa\.gov\/thredds\/dodsC\/model-loofs-files\/\d{4}\/\d{2})\/loofs\.t(?:00|06|12|18)z\.\d{8}\.fields\.n00[0-6]\.nc\.ascii$/.test(
      value,
    )
  )
}

export function smocSourceUrlIsValid(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    value.length <= 4096 &&
    /^https:\/\/marine-api\.open-meteo\.com\/v1\/marine\?[A-Za-z0-9_.,=&:%-]+$/.test(value)
  )
}

const sourceUrlFor = (source: SurfaceCurrentSource, value: unknown): value is string =>
  source === 'noaa-loofs' ? sourceUrlIsValid(value) : smocSourceUrlIsValid(value)

function parsePublicCells(value: unknown): PublicSurfaceCurrentCell[] | null {
  if (!Array.isArray(value) || value.length < 1 || value.length > MAX_CELLS) return null
  const cells: PublicSurfaceCurrentCell[] = []
  for (const [index, cell] of value.entries()) {
    if (
      !isRecord(cell) ||
      !hasOnlyKeys(cell, ['element', 'distanceM']) ||
      cell.element !== index ||
      !numberIn(cell.distanceM, 0, 20_037_509)
    )
      return null
    cells.push({ element: index, distanceM: cell.distanceM })
  }
  return cells
}

function parseCells(value: unknown): SurfaceCurrentCell[] | null {
  if (!Array.isArray(value) || value.length < 1 || value.length > MAX_CELLS) return null
  const cells: SurfaceCurrentCell[] = []
  for (const [index, cell] of value.entries()) {
    if (
      !isRecord(cell) ||
      !hasOnlyKeys(cell, ['element', 'latitude', 'longitude', 'distanceM']) ||
      cell.element !== index ||
      !numberIn(cell.latitude, -90, 90) ||
      !numberIn(cell.longitude, -180, 180) ||
      !numberIn(cell.distanceM, 0, 20_037_509)
    )
      return null
    cells.push({
      element: index,
      latitude: cell.latitude,
      longitude: cell.longitude,
      distanceM: cell.distanceM,
    })
  }
  return cells
}

const toPublicCell = ({ element, distanceM }: SurfaceCurrentCell): PublicSurfaceCurrentCell => ({
  element,
  distanceM,
})

/** Drops the route fingerprint and grid coordinates before an estimate leaves the cache. */
export function toPublicSurfaceCurrentEstimate({
  routeFingerprint: _routeFingerprint,
  cells,
  ...current
}: SurfaceCurrentEstimate): PublicSurfaceCurrentEstimate {
  return cells ? { ...current, cells: cells.map(toPublicCell) } : current
}

function parseSample(
  value: unknown,
  startMs: number,
  durationS: number,
  source: SurfaceCurrentSource,
  cellCount: number,
): SurfaceCurrentSample | null {
  if (
    !isRecord(value) ||
    !hasOnlyKeys(value, [
      'elapsedS',
      'speedMps',
      'directionDeg',
      'uMps',
      'vMps',
      'element',
      'validTime',
      'cycleTime',
      'sourceUrl',
    ]) ||
    !numberIn(value.elapsedS, 0, durationS) ||
    !nullableNumber(value.speedMps, 0, MAX_SPEED_MPS) ||
    !nullableNumber(value.directionDeg, 0, 360 - Number.EPSILON) ||
    !nullableNumber(value.uMps, -MAX_SPEED_MPS, MAX_SPEED_MPS) ||
    !nullableNumber(value.vMps, -MAX_SPEED_MPS, MAX_SPEED_MPS)
  )
    return null
  const { elapsedS, speedMps, directionDeg, uMps, vMps } = value
  if (speedMps === null) {
    if (
      [
        directionDeg,
        uMps,
        vMps,
        value.element,
        value.validTime,
        value.cycleTime,
        value.sourceUrl,
      ].some(item => item !== null)
    )
      return null
    return {
      elapsedS,
      speedMps,
      directionDeg,
      uMps,
      vMps,
      element: null,
      validTime: null,
      cycleTime: null,
      sourceUrl: null,
    }
  }
  const loofs = source === 'noaa-loofs'
  if (
    uMps === null ||
    vMps === null ||
    !numberIn(value.element, 0, loofs ? 100_000 : cellCount - 1) ||
    !Number.isInteger(value.element) ||
    !timestamp(value.validTime) ||
    (loofs ? !timestamp(value.cycleTime) : value.cycleTime !== null) ||
    !sourceUrlFor(source, value.sourceUrl)
  )
    return null
  const expectedDirection = direction(uMps, vMps)
  const validMs = Date.parse(value.validTime),
    cycleTime = typeof value.cycleTime === 'string' ? value.cycleTime : null,
    cycleMs = cycleTime === null ? null : Date.parse(cycleTime)
  const sampleMs = startMs + elapsedS * 1_000
  if (
    Math.abs(speedMps - Math.hypot(uMps, vMps)) > 1e-6 ||
    (expectedDirection === null
      ? directionDeg !== null
      : directionDeg === null || Math.abs(expectedDirection - directionDeg) > 1e-6) ||
    validMs % HOUR_MS !== 0 ||
    (cycleMs !== null &&
      (cycleMs % (6 * HOUR_MS) !== 0 || cycleMs < validMs || cycleMs - validMs > 6 * HOUR_MS)) ||
    sampleMs < validMs ||
    sampleMs > validMs + HOUR_MS
  )
    return null
  return {
    elapsedS,
    speedMps,
    directionDeg,
    uMps,
    vMps,
    element: value.element,
    validTime: value.validTime,
    cycleTime,
    sourceUrl: value.sourceUrl,
  }
}

export function parsePublicSurfaceCurrentEstimate(
  value: unknown,
): PublicSurfaceCurrentEstimate | null {
  if (
    !isRecord(value) ||
    !hasOnlyKeys(value, [
      'source',
      'sourceKind',
      'formulaId',
      'formulaVersion',
      'activityId',
      'start',
      'end',
      'computedAt',
      'summary',
      'samples',
      'spatialSamplingModel',
      'temporalSamplingModel',
      'layer',
      'cells',
    ]) ||
    (value.source !== 'noaa-loofs' && value.source !== 'copernicus-smoc') ||
    value.sourceKind !== 'modeled' ||
    value.formulaId !== 'garden-surface-current-v1' ||
    value.formulaVersion !== 1 ||
    value.spatialSamplingModel !== SPATIAL_MODEL[value.source] ||
    value.temporalSamplingModel !== 'hourly-linear-vector' ||
    value.layer !== 0 ||
    stravaId(value.activityId) === null ||
    !timestamp(value.start) ||
    !timestamp(value.end) ||
    !numberIn(value.computedAt, 0, Number.MAX_SAFE_INTEGER) ||
    !isRecord(value.summary) ||
    !Array.isArray(value.samples) ||
    value.samples.length < 2 ||
    value.samples.length > MAX_SAMPLES
  )
    return null
  const source: SurfaceCurrentSource = value.source
  const cells = source === 'copernicus-smoc' ? parsePublicCells(value.cells) : null
  if (source === 'copernicus-smoc' ? !cells : value.cells !== undefined) return null
  const startMs = Date.parse(value.start),
    durationS = (Date.parse(value.end) - startMs) / 1_000
  const summary = value.summary
  if (
    durationS <= 0 ||
    durationS > 43_200 ||
    value.computedAt < startMs ||
    !hasOnlyKeys(summary, [
      'averageSpeedMps',
      'averageDirectionDeg',
      'coveragePct',
      'coveredDurationS',
      'elapsedDurationS',
      'waterTemperatureC',
      'waveHeightM',
    ]) ||
    (summary.waterTemperatureC !== undefined &&
      !nullableNumber(summary.waterTemperatureC, -5, 45)) ||
    (summary.waveHeightM !== undefined && !nullableNumber(summary.waveHeightM, 0, 30)) ||
    !nullableNumber(summary.averageSpeedMps, 0, MAX_SPEED_MPS) ||
    !nullableNumber(summary.averageDirectionDeg, 0, 360 - Number.EPSILON) ||
    !numberIn(summary.coveragePct, 0, 100) ||
    !numberIn(summary.coveredDurationS, 0, durationS) ||
    !numberIn(summary.elapsedDurationS, durationS, durationS) ||
    Math.abs(summary.coveragePct - (summary.coveredDurationS / durationS) * 100) > 1e-4 ||
    (summary.coveredDurationS === 0
      ? summary.averageSpeedMps !== null || summary.averageDirectionDeg !== null
      : summary.averageSpeedMps === null)
  )
    return null
  const samples: SurfaceCurrentSample[] = []
  for (const raw of value.samples) {
    const sample = parseSample(raw, startMs, durationS, source, cells?.length ?? 0)
    if (!sample || (samples.length > 0 && sample.elapsedS <= samples[samples.length - 1].elapsedS))
      return null
    samples.push(sample)
  }
  if (
    samples[0].elapsedS !== 0 ||
    samples[samples.length - 1].elapsedS !== durationS ||
    (summary.coveredDurationS > 0 && samples.filter(sample => sample.speedMps !== null).length < 2)
  )
    return null
  const waterTemperatureC = summary.waterTemperatureC as number | null | undefined,
    waveHeightM = summary.waveHeightM as number | null | undefined
  return {
    source,
    sourceKind: 'modeled',
    formulaId: 'garden-surface-current-v1',
    formulaVersion: 1,
    activityId: stravaId(value.activityId)!,
    start: value.start,
    end: value.end,
    computedAt: value.computedAt,
    summary: {
      averageSpeedMps: summary.averageSpeedMps,
      averageDirectionDeg: summary.averageDirectionDeg,
      coveragePct: summary.coveragePct,
      coveredDurationS: summary.coveredDurationS,
      elapsedDurationS: summary.elapsedDurationS,
      ...(waterTemperatureC === undefined ? {} : { waterTemperatureC }),
      ...(waveHeightM === undefined ? {} : { waveHeightM }),
    },
    samples,
    spatialSamplingModel: SPATIAL_MODEL[source],
    temporalSamplingModel: 'hourly-linear-vector',
    layer: 0,
    ...(cells ? { cells } : {}),
  }
}

export function parseSurfaceCurrentEstimate(value: unknown): SurfaceCurrentEstimate | null {
  if (
    !isRecord(value) ||
    typeof value.routeFingerprint !== 'string' ||
    value.routeFingerprint.length === 0 ||
    value.routeFingerprint.length > 256
  )
    return null
  const { routeFingerprint, cells: rawCells, ...publicValue } = value
  const cells = rawCells === undefined ? undefined : parseCells(rawCells)
  if (cells === null) return null
  const parsed = parsePublicSurfaceCurrentEstimate(
    cells ? { ...publicValue, cells: cells.map(toPublicCell) } : publicValue,
  )
  if (!parsed) return null
  const { cells: _publicCells, ...rest } = parsed
  return { ...rest, routeFingerprint, ...(cells ? { cells } : {}) }
}
