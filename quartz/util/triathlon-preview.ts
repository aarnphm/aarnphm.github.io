import type { ActivitySummary, DailyPoint } from '../plugins/stores/analytics'
import type { ActivityKind, StravaActivityDetail } from '../plugins/stores/strava'
import type { FullSlug } from './path'
import { stravaId } from './strava-id'
import { decodeActivityComparisonAnchor } from './triathlon-comparison'
import {
  triathlonActivityAnchor,
  triathlonDateFromSlug,
  triathlonDaySlug,
} from './triathlon-date-route'
import { TRIATHLON_HOSTNAME, triathlonAssetPathname, triathlonHostUrl } from './triathlon-host'
import { activityGpsSegments, simplifyMapRoute } from './triathlon-map-route'
import { isRecord } from './type-guards'

// The day page and its detail shards weigh megabytes; a link preview reads this ~1 KB summary instead.
export const TRIATHLON_PREVIEW_KIND = 'triathlon-preview-v1'
export const TRIATHLON_CALENDAR_PREVIEW_KIND = 'triathlon-calendar-preview-v1'

const PREVIEW_KINDS: readonly ActivityKind[] = [
  'swim',
  'bike',
  'run',
  'strength',
  'walk',
  'hike',
  'yoga',
  'treatment',
  'sauna',
]
const TRACE_BOX = 100
const POOL_WIDTH = 100
const POOL_HEIGHT = 40
// In Apple pool data, wall pauses inside a set stay under 10 s and set breaks run longer.
const POOL_REST_S = 10
const TRACE_MIN_EXTENT_M = 150
const CALC_SHARE = /^calculator-\d+-[ap]-[im](?:-\d+){5}$/

export interface TriathlonPreviewActivity {
  id: string
  sport: ActivityKind
  name: string
  distanceKm: number
  movingTimeS: number
  elevationM: number
  avgHr: number | null
  /** Device-measured power only; Strava estimates stay out of the preview. */
  avgWatts: number | null
  npWatts: number | null
  swimPaceSPer100m: number | null
  /** Garden-computed training load, not a provider measurement. */
  load: number | null
  location: string | null
  virtual: boolean
  /** Strava EBikeRide; absent from older payloads. */
  electric?: boolean
  /** Run venue metadata; absent from older payloads. */
  runEnvironment?: 'track' | 'treadmill'
  trackLengthM?: number
  /** Route shape as SVG path data in a 100×100 box; no coordinates leave the build. */
  trace: string | null
  /** Pool swims only: lengths on an elapsed-time axis, absent from older payloads. */
  pool?: TriathlonPoolChart | null
}

/**
 * SVG path data in a 100×40 box, one step per set: x is elapsed time, height is the set's mean
 * speed, and rests stay empty, like a structured-workout graph. `other` holds mostly non-freestyle sets.
 */
export interface TriathlonPoolChart {
  free: string
  other: string
}

export interface TriathlonPreview {
  kind: typeof TRIATHLON_PREVIEW_KIND
  date: string
  event: string | null
  load: number | null
  form: { ctl: number; atl: number; tsb: number } | null
  activities: TriathlonPreviewActivity[]
}

export type TriathlonPreviewTarget =
  | { kind: 'day'; date: string; activityId: string | null }
  | { kind: 'comparison'; ids: string[] }
  | { kind: 'calendar'; year: number | null; view: 'list' | 'year' }
  | { kind: 'calculator'; raw: string }
  | { kind: 'hub' }

export interface TriathlonCalendarPreviewEvent {
  name: string
  date: string | null
  location: string
  kind: string
}

export interface TriathlonCalendarPreviewSeason {
  year: number
  events: TriathlonCalendarPreviewEvent[]
}

export interface TriathlonCalendarPreview {
  kind: typeof TRIATHLON_CALENDAR_PREVIEW_KIND
  seasons: TriathlonCalendarPreviewSeason[]
}

export const triathlonPreviewSlug = (date: string): FullSlug =>
  `static/triathlon/preview/${date}` as FullSlug

export const triathlonCalendarPreviewSlug = (): FullSlug =>
  'static/triathlon/preview/calendar' as FullSlug

export const triathlonPreviewUrl = (date: string, reference: string): URL =>
  new URL(`/${triathlonPreviewSlug(date)}.json`, reference)

export const triathlonCalendarPreviewUrl = (reference: string): URL =>
  new URL(`/${triathlonCalendarPreviewSlug()}.json`, reference)

export const triathlonPopoverDomId = (target: TriathlonPreviewTarget, distance: string): string => {
  switch (target.kind) {
    case 'day':
      return `popover-triathlon-${target.date}-${target.activityId ?? 'day'}-${distance}`
    case 'comparison':
      return `popover-triathlon-comparison-${target.ids.join('-')}-${distance}`
    case 'calendar':
      return `popover-triathlon-calendar-${target.year ?? 'all'}-${target.view}`
    case 'calculator':
      return `popover-triathlon-calc-${target.raw}`
    case 'hub':
      return `popover-triathlon-hub-${distance}`
  }
}

/** The day page on the reference's host: `/triathlon/on/…` on the apex, `/on/…` on the microsite. */
export function triathlonPreviewDayHref(date: string, reference: string): string {
  const url = new URL(`/${triathlonDaySlug(date) ?? ''}`, reference)
  return url.hostname === TRIATHLON_HOSTNAME ? triathlonHostUrl(url) : url.toString()
}

const calendarView = (hash: string): TriathlonPreviewTarget | null => {
  const bare = hash.replace(/^#/, '')
  if (bare === '' || bare === 'list') return { kind: 'calendar', year: null, view: 'list' }
  if (bare === 'year') return { kind: 'calendar', year: null, view: 'year' }
  const yearView = /^(\d{4})-year$/.exec(bare)
  if (yearView) return { kind: 'calendar', year: Number(yearView[1]), view: 'year' }
  const year = /^(\d{4})$/.exec(bare)
  if (year) return { kind: 'calendar', year: Number(year[1]), view: 'list' }
  return null
}

/** Day, comparison, calendar, calculator and hub links, including embed source hashes. */
export function triathlonPreviewTarget(
  href: string,
  reference?: string,
): TriathlonPreviewTarget | null {
  if (!URL.canParse(href, reference)) return null
  const url = new URL(href, reference)
  const pathname =
    url.hostname === TRIATHLON_HOSTNAME ? triathlonAssetPathname(url.pathname) : url.pathname
  const path = pathname.replace(/^\/+|\/+$/g, '').replace(/\.html?$/, '')
  const hash = decodeURIComponent(url.hash)
  const bare = hash.replace(/^#/, '')

  const date = triathlonDateFromSlug(path)
  if (date) {
    const activityId = /(\d+)$/.exec(hash)?.[1]
    return {
      kind: 'day',
      date,
      activityId:
        activityId && `#${triathlonActivityAnchor(activityId)}` === hash ? activityId : null,
    }
  }

  if (path === 'triathlon/calendar') return calendarView(hash)

  const comparison = decodeActivityComparisonAnchor(bare)
  if (comparison) return { kind: 'comparison', ids: comparison }
  if (CALC_SHARE.test(bare)) return { kind: 'calculator', raw: bare }

  if (path === 'triathlon' || path === 'triathlon/index') {
    const hashed = bare.split('#').find(part => triathlonDaySlug(part))
    if (hashed) return { kind: 'day', date: hashed, activityId: null }
    return { kind: 'hub' }
  }
  return null
}

export function buildTriathlonCalendarPreview(
  calendars: readonly {
    year: number
    events: readonly { name: string; date: string | null; location: string; kind: string }[]
  }[],
): TriathlonCalendarPreview {
  return {
    kind: TRIATHLON_CALENDAR_PREVIEW_KIND,
    seasons: calendars.map(season => ({
      year: season.year,
      events: season.events.map(event => ({
        name: event.name,
        date: event.date,
        location: event.location,
        kind: event.kind,
      })),
    })),
  }
}

const round = (value: number, digits: number): number => {
  const scale = 10 ** digits
  return Math.round(value * scale) / scale
}

function previewTrace(detail: StravaActivityDetail): string | null {
  const segments = activityGpsSegments(detail)
  if (segments.length === 0) return null
  const lat = segments[0][0].lat
  const scaleX = Math.cos((lat * Math.PI) / 180) * 111_320
  let minX = Infinity
  let maxX = -Infinity
  let minY = Infinity
  let maxY = -Infinity
  for (const segment of segments)
    for (const point of segment) {
      const x = point.lng * scaleX
      const y = -point.lat * 111_320
      minX = Math.min(minX, x)
      maxX = Math.max(maxX, x)
      minY = Math.min(minY, y)
      maxY = Math.max(maxY, y)
    }
  const extent = Math.max(maxX - minX, maxY - minY)
  if (!Number.isFinite(extent) || extent < TRACE_MIN_EXTENT_M) return null
  const scale = TRACE_BOX / extent
  const offsetX = (TRACE_BOX - (maxX - minX) * scale) / 2
  const offsetY = (TRACE_BOX - (maxY - minY) * scale) / 2
  const commands: string[] = []
  for (const segment of segments) {
    const points = simplifyMapRoute(segment, extent / 160)
    if (points.length < 2) continue
    points.forEach((point, index) => {
      const x = round((point.lng * scaleX - minX) * scale + offsetX, 1)
      const y = round((-point.lat * 111_320 - minY) * scale + offsetY, 1)
      commands.push(`${index === 0 ? 'M' : 'L'}${x} ${y}`)
    })
  }
  return commands.length > 1 ? commands.join('') : null
}

function poolChart(detail: StravaActivityDetail): TriathlonPoolChart | null {
  if (detail.sport !== 'swim' || detail.swimLocation !== 'pool') return null
  const lengths = detail.swimIntervals.filter(
    length =>
      length.distanceM > 0 && length.durationS > 0 && length.endElapsedS > length.startElapsedS,
  )
  if (lengths.length < 2) return null

  // A pause at the wall of POOL_REST_S or more ends a set; each set becomes one step.
  const sets: { from: number; to: number; distanceM: number; swimS: number; freeM: number }[] = []
  for (const length of lengths) {
    const last = sets[sets.length - 1]
    const freeM = length.stroke === null || length.stroke === 'freestyle' ? length.distanceM : 0
    if (last && length.startElapsedS - last.to < POOL_REST_S) {
      last.to = Math.max(last.to, length.endElapsedS)
      last.distanceM += length.distanceM
      last.swimS += length.durationS
      last.freeM += freeM
    } else {
      sets.push({
        from: length.startElapsedS,
        to: length.endElapsedS,
        distanceM: length.distanceM,
        swimS: length.durationS,
        freeM,
      })
    }
  }
  const start = sets[0].from
  const span = sets[sets.length - 1].to - start
  if (!(span > 0)) return null

  const speeds = sets.map(set => set.distanceM / set.swimS)
  const floor = Math.min(...speeds) * 0.8
  const range = Math.max(Math.max(...speeds) - floor, 1e-6)
  const x = (elapsed: number) => round(((elapsed - start) / span) * POOL_WIDTH, 2)
  const paths = { free: [] as string[], other: [] as string[] }
  sets.forEach((set, index) => {
    const level = (speeds[index] - floor) / range
    const top = round(POOL_HEIGHT * (1 - (0.25 + 0.75 * level)), 2)
    const kind = set.freeM * 2 >= set.distanceM ? 'free' : 'other'
    paths[kind].push(`M${x(set.from)} ${POOL_HEIGHT}V${top}H${x(set.to)}V${POOL_HEIGHT}Z`)
  })
  return { free: paths.free.join(''), other: paths.other.join('') }
}

const positive = (value: number | null | undefined): number | null =>
  value != null && Number.isFinite(value) && value > 0 ? value : null

export function buildTriathlonPreview(input: {
  date: string
  details: readonly StravaActivityDetail[]
  activities: ReadonlyMap<string, Pick<ActivitySummary, 'load'>>
  daily: Pick<DailyPoint, 'load' | 'ctl' | 'atl' | 'tsb'> | null
  event: string | null
}): TriathlonPreview {
  const activities = [...input.details]
    .sort((left, right) => left.start.localeCompare(right.start))
    .map(
      (detail): TriathlonPreviewActivity => ({
        id: detail.id,
        sport: detail.sport,
        name: detail.name,
        distanceKm: round(detail.distanceKm, 3),
        movingTimeS: Math.round(detail.movingTimeS),
        elevationM: Math.round(detail.elevationM),
        avgHr: positive(detail.avgHr),
        avgWatts: detail.deviceWatts ? positive(detail.avgWatts) : null,
        npWatts: detail.deviceWatts ? positive(detail.npWatts) : null,
        swimPaceSPer100m: detail.sport === 'swim' ? positive(detail.swimPaceSPer100m) : null,
        load: input.activities.get(detail.id)?.load ?? null,
        location: detail.location,
        virtual: detail.virtual === true,
        electric: detail.electric === true,
        runEnvironment: detail.runEnvironment,
        trackLengthM: positive(detail.trackLengthM) ?? undefined,
        trace: previewTrace(detail),
        pool: poolChart(detail),
      }),
    )
  return {
    kind: TRIATHLON_PREVIEW_KIND,
    date: input.date,
    event: input.event,
    load: input.daily ? round(input.daily.load, 1) : null,
    form: input.daily
      ? {
          ctl: round(input.daily.ctl, 1),
          atl: round(input.daily.atl, 1),
          tsb: round(input.daily.tsb, 1),
        }
      : null,
    activities,
  }
}

const finiteOrNull = (value: unknown): value is number | null =>
  value === null || (typeof value === 'number' && Number.isFinite(value))

function isPreviewActivity(value: unknown): value is TriathlonPreviewActivity {
  return (
    isRecord(value) &&
    typeof value.id === 'string' &&
    stravaId(value.id) === value.id &&
    PREVIEW_KINDS.includes(value.sport as ActivityKind) &&
    typeof value.name === 'string' &&
    typeof value.distanceKm === 'number' &&
    typeof value.movingTimeS === 'number' &&
    typeof value.elevationM === 'number' &&
    finiteOrNull(value.avgHr) &&
    finiteOrNull(value.avgWatts) &&
    finiteOrNull(value.npWatts) &&
    finiteOrNull(value.swimPaceSPer100m) &&
    finiteOrNull(value.load) &&
    (value.location === null || typeof value.location === 'string') &&
    typeof value.virtual === 'boolean' &&
    (value.electric === undefined || typeof value.electric === 'boolean') &&
    (value.runEnvironment === undefined ||
      value.runEnvironment === 'track' ||
      value.runEnvironment === 'treadmill') &&
    (value.trackLengthM === undefined ||
      (typeof value.trackLengthM === 'number' &&
        Number.isFinite(value.trackLengthM) &&
        value.trackLengthM > 0)) &&
    (value.trace === null || typeof value.trace === 'string') &&
    (value.pool === undefined ||
      value.pool === null ||
      (isRecord(value.pool) &&
        typeof value.pool.free === 'string' &&
        typeof value.pool.other === 'string'))
  )
}

export function readTriathlonPreview(value: unknown, date: string): TriathlonPreview | null {
  if (!isRecord(value) || value.kind !== TRIATHLON_PREVIEW_KIND || value.date !== date) return null
  const { form } = value
  const validForm =
    form === null ||
    (isRecord(form) && [form.ctl, form.atl, form.tsb].every(n => typeof n === 'number'))
  if (
    (value.event !== null && typeof value.event !== 'string') ||
    !finiteOrNull(value.load) ||
    !validForm ||
    !Array.isArray(value.activities) ||
    !value.activities.every(isPreviewActivity)
  )
    return null
  return value as unknown as TriathlonPreview
}

const isCalendarEvent = (value: unknown): value is TriathlonCalendarPreviewEvent =>
  isRecord(value) &&
  typeof value.name === 'string' &&
  (value.date === null || typeof value.date === 'string') &&
  typeof value.location === 'string' &&
  typeof value.kind === 'string'

export function readTriathlonCalendarPreview(value: unknown): TriathlonCalendarPreview | null {
  if (
    !isRecord(value) ||
    value.kind !== TRIATHLON_CALENDAR_PREVIEW_KIND ||
    !Array.isArray(value.seasons)
  )
    return null
  const seasons = value.seasons.filter(
    (season): season is TriathlonCalendarPreviewSeason =>
      isRecord(season) &&
      typeof season.year === 'number' &&
      Array.isArray(season.events) &&
      season.events.every(isCalendarEvent),
  )
  if (seasons.length !== value.seasons.length) return null
  return { kind: TRIATHLON_CALENDAR_PREVIEW_KIND, seasons }
}
