import { parseSauna, type SaunaTrackingEntry } from './sauna-tracking'
export {
  manualSaunaActivityId,
  parseSaunaTemperatureC,
  SAUNA_LOCATIONS,
  type SaunaLocation,
  type SaunaPhase,
  type SaunaCooldown,
  type SaunaTrackingEntry,
  type ManualSaunaEntry,
} from './sauna-tracking'
import { stravaId } from '../../util/strava-id'
export interface TrackEntry {
  date: string
  weightLbs: number | null
  weightKg: number | null
  windKph: number | null
  windDir: string | null
  race: boolean
  event: string | null
}

export interface RaceEvent {
  date: string
  event: string | null
}

export interface ManualFuelingEntry {
  date: string
  activityId: string
  caloriesConsumed: number
}

export interface StrengthSet {
  repetitions: number | null
  durationS: number | null
  weightKg: number | null
}

export interface StrengthExercise {
  name: string
  instructions?: string
  setCount: number
  repetitions: number | null
  durationS: number | null
  sets: StrengthSet[]
}

export interface ManualStrengthEntry {
  date: string
  activityId: string
  volumeKg: number | null
  totalSets: number | null
  totalReps: number | null
  exercises: StrengthExercise[]
}

export interface ActivityMoveSet {
  repetitions: number
  perSide: boolean
}

export interface ActivityMove {
  name: string
  sets: ActivityMoveSet[]
}

export interface ManualMovesEntry {
  date: string
  activityId: string
  moves: ActivityMove[]
}

export interface TrainingExclusion {
  date: string
  activityId: string
}

export interface ActivityTrackingEntry {
  activityId: string
  garminActivityId: number | null
  runEnvironment?: 'track' | 'treadmill'
  trackLengthM?: number
  wahooFitPath?: string
  power?: 'wahoo' | 'strava' | 'garmin'
  computer?: string
  virtual: boolean
}

export interface TrackingData {
  activities: ActivityTrackingEntry[]
  days: TrackEntry[]
  races: RaceEvent[]
  fueling: ManualFuelingEntry[]
  strength: ManualStrengthEntry[]
  moves: ManualMovesEntry[]
  sauna: SaunaTrackingEntry[]
  trainingExclusions: TrainingExclusion[]
}

export interface ParsedTrackingBlock {
  day: TrackEntry | null
  activity: ActivityTrackingEntry | null
  fueling: ManualFuelingEntry | null
  strength: ManualStrengthEntry | null
  moves: ManualMovesEntry | null
  sauna: SaunaTrackingEntry | null
  trainingExclusion: TrainingExclusion | null
}

const LB_TO_KG = 0.45359237

const massKg = (value: number, unit: string): number =>
  Math.round(value * (unit.toLowerCase().startsWith('lb') ? LB_TO_KG : 1) * 1_000) / 1_000

const parseStrengthDuration = (value: string): number | null => {
  const match = /^(?:(\d+)m)?\s*(?:(\d+)s)?$/i.exec(value.trim())
  if (!match || (match[1] == null && match[2] == null)) return null
  return Number(match[1] ?? 0) * 60 + Number(match[2] ?? 0)
}

const parseStrengthEffort = (value: string): StrengthSet | null => {
  const parts = value.split(/\s*@\s*/)
  if (parts.length > 2) return null
  const repetitions = /^(\d+)\s+reps?$/i.exec(parts[0])
  const durationS = repetitions ? null : parseStrengthDuration(parts[0])
  if (!repetitions && durationS == null) return null
  let weightKg: number | null = null
  if (parts[1] != null) {
    const weight = /^(\d+(?:\.\d+)?)\s*(kg|lbs?)$/i.exec(parts[1])
    if (!weight) return null
    weightKg = massKg(Number(weight[1]), weight[2])
  }
  return { repetitions: repetitions ? Number(repetitions[1]) : null, durationS, weightKg }
}

const parseStrengthExercise = (value: string): StrengthExercise | null => {
  const [rawName, ...rawEfforts] = value.split('|').map(part => part.trim())
  if (!rawName || rawEfforts.length === 0 || rawEfforts.some(effort => !effort)) return null
  if (rawEfforts.length === 1) {
    const aggregate = /^(\d+)\s+sets?(?:\s*\/\s*(.+))?$/i.exec(rawEfforts[0])
    if (aggregate) {
      const effort = aggregate[2] ? parseStrengthEffort(aggregate[2]) : null
      if (aggregate[2] && !effort) return null
      return {
        name: rawName,
        setCount: Number(aggregate[1]),
        repetitions: effort?.repetitions ?? null,
        durationS: effort?.durationS ?? null,
        sets: [],
      }
    }
  }
  const sets = rawEfforts.map(parseStrengthEffort)
  if (sets.some(set => set == null)) return null
  const parsedSets = sets.filter((set): set is StrengthSet => set != null)
  const repetitions = parsedSets.reduce((total, set) => total + (set.repetitions ?? 0), 0)
  const durationS = parsedSets.reduce((total, set) => total + (set.durationS ?? 0), 0)
  return {
    name: rawName,
    setCount: parsedSets.length,
    repetitions: parsedSets.some(set => set.repetitions != null) ? repetitions : null,
    durationS: parsedSets.some(set => set.durationS != null) ? durationS : null,
    sets: parsedSets,
  }
}

const parseActivityMove = (value: string): ActivityMove | null => {
  const [rawName, ...rawSets] = value.split('|').map(part => part.trim())
  if (!rawName || rawSets.length === 0 || rawSets.some(set => !set)) return null
  const sets = rawSets.flatMap(set => {
    const match = /^(\d+)\s+reps?(\s+per\s+side)?$/i.exec(set)
    if (!match) return []
    const repetitions = Number(match[1])
    return Number.isSafeInteger(repetitions) && repetitions > 0
      ? [{ repetitions, perSide: match[2] != null }]
      : []
  })
  return sets.length === rawSets.length ? { name: rawName, sets } : null
}

const parseOptionalActivityId = (value: string | undefined): number | null | undefined => {
  if (value == null || value === '') return null
  if (!/^\d+$/.test(value)) return undefined
  const activityId = Number(value)
  return Number.isSafeInteger(activityId) && activityId > 0 ? activityId : undefined
}

const parseOptionalStravaId = (value: string | undefined): string | null | undefined =>
  value == null || value === '' ? null : (stravaId(value) ?? undefined)

export function parseTrackingMeta(meta: string | null | undefined): {
  race: boolean
  event: string | null
} {
  let race = false
  let event: string | null = null
  if (!meta) return { race, event }
  const re = /(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|(\S+))/g
  let m: RegExpExecArray | null
  while ((m = re.exec(meta)) !== null) {
    const key = m[1].toLowerCase()
    const val = m[2] ?? m[3] ?? m[4] ?? ''
    if (key === 'race') race = val === 'true' || val === '1' || val === 'yes'
    else if (key === 'event') event = val
  }
  return { race, event }
}

export function parseTrackingBlock(
  meta: string | null | undefined,
  value: string,
): ParsedTrackingBlock | null {
  const body: Record<string, string> = {}
  const exerciseValues: string[] = []
  const moveValues: string[] = []
  for (const line of value.split('\n')) {
    const idx = line.indexOf(':')
    if (idx < 0) continue
    const k = line.slice(0, idx).trim().toLowerCase()
    const v = line.slice(idx + 1).trim()
    if (k === 'exercise') exerciseValues.push(v)
    else if (k === 'move') moveValues.push(v)
    else if (k) body[k] = v
  }
  const linkedActivityId = parseOptionalStravaId(body.activity)
  const garminActivityId = parseOptionalActivityId(body.garmin)
  const wahooFitPath = body.wahoo == null ? null : parseWahooFitLink(body.wahoo)
  const computer = body.computer || undefined
  const runEnvironment = body.runenvironment?.toLowerCase()
  const trackLengthM = body.tracklengthm == null ? undefined : Number(body.tracklengthm)
  const virtual = body.virtual?.toLowerCase()
  const power = body.power?.toLowerCase()
  const activity: ActivityTrackingEntry | null =
    linkedActivityId != null &&
    garminActivityId !== undefined &&
    (body.wahoo == null || wahooFitPath != null) &&
    (power == null || power === 'wahoo' || power === 'strava' || power === 'garmin') &&
    (runEnvironment == null || runEnvironment === 'track' || runEnvironment === 'treadmill') &&
    (trackLengthM == null || (Number.isFinite(trackLengthM) && trackLengthM > 0)) &&
    (trackLengthM == null || runEnvironment === 'track') &&
    (garminActivityId != null ||
      wahooFitPath != null ||
      computer != null ||
      virtual != null ||
      power != null ||
      runEnvironment != null) &&
    (virtual == null || virtual === 'true' || virtual === 'false')
      ? {
          activityId: linkedActivityId,
          garminActivityId,
          ...(runEnvironment ? { runEnvironment } : {}),
          ...(trackLengthM != null ? { trackLengthM } : {}),
          ...(wahooFitPath ? { wahooFitPath } : {}),
          ...(power ? { power } : {}),
          ...(computer ? { computer } : {}),
          virtual: virtual === 'true',
        }
      : null
  const sauna = parseSauna(body, parseOptionalStravaId(body.sauna ?? body.strava), garminActivityId)
  if (body.sauna != null && !sauna) return null
  const date = body.date
  if (!date)
    return activity || sauna
      ? {
          day: null,
          activity,
          fueling: null,
          strength: null,
          moves: null,
          sauna,
          trainingExclusion: null,
        }
      : null
  if (!/^\d{4}-\d{2}-\d{2}/.test(date)) return null
  const wl = body.weight != null ? Number(body.weight) : NaN
  const weightLbs = Number.isFinite(wl) ? wl : null
  const weightKg = weightLbs != null ? Math.round(weightLbs * LB_TO_KG * 10) / 10 : null
  const wind =
    /^(\d+(?:\.\d+)?)\s*(kph|km\/h|mph)?(?:\s+(?:\d+(?:\.\d+)?)?\s*([nsew]{1,3})?)?$/i.exec(
      body.wind ?? '',
    )
  const windKph = wind
    ? Math.round(Number(wind[1]) * (wind[2]?.toLowerCase() === 'mph' ? 1.609 : 1))
    : null
  const windDir = wind?.[3] ? wind[3].toUpperCase() : null
  const { race, event } = parseTrackingMeta(meta)
  const day = { date: date.slice(0, 10), weightLbs, weightKg, windKph, windDir, race, event }
  const activityId = stravaId(body.activity)
  const caloriesConsumed = Number(body.fueling)
  const fueling =
    activityId !== null && Number.isFinite(caloriesConsumed) && caloriesConsumed >= 0
      ? { date: day.date, activityId, caloriesConsumed }
      : null
  const strengthActivityId = sauna?.stravaActivityId ?? sauna?.id ?? activityId
  const strengthVolume = /^(\d+(?:\.\d+)?)\s*(kg|lbs?)$/i.exec(body.strengthvolume ?? '')
  const totalSets = Number(body.strengthsets)
  const totalReps = Number(body.strengthreps)
  const exercises = exerciseValues
    .map(parseStrengthExercise)
    .filter((exercise): exercise is StrengthExercise => exercise != null)
  const hasStrengthData =
    strengthVolume != null ||
    (Number.isSafeInteger(totalSets) && totalSets > 0) ||
    (Number.isSafeInteger(totalReps) && totalReps >= 0) ||
    exercises.length > 0
  const strength =
    hasStrengthData && strengthActivityId !== null
      ? {
          date: day.date,
          activityId: strengthActivityId,
          volumeKg: strengthVolume ? massKg(Number(strengthVolume[1]), strengthVolume[2]) : null,
          totalSets: Number.isSafeInteger(totalSets) && totalSets > 0 ? totalSets : null,
          totalReps: Number.isSafeInteger(totalReps) && totalReps >= 0 ? totalReps : null,
          exercises,
        }
      : null
  const parsedMoves = moveValues
    .map(parseActivityMove)
    .filter((move): move is ActivityMove => move != null)
  const moves =
    parsedMoves.length > 0 && activityId !== null
      ? { date: day.date, activityId, moves: parsedMoves }
      : null
  const skipTraining = ['true', '1', 'yes'].includes(body.skiptraining?.toLowerCase() ?? '')
  const trainingExclusion =
    skipTraining && activityId !== null ? { date: day.date, activityId } : null
  return { day, activity, fueling, strength, moves, sauna, trainingExclusion }
}

export function parseWahooFitLink(value: string): string | null {
  const match = /^\[\[([^\]|#]+)(?:\|[^\]]+)?\]\]$/.exec(value.trim())
  const path = match?.[1]?.trim()
  if (
    !path?.startsWith('triathlon/wahoo/') ||
    !path.toLowerCase().endsWith('.fit') ||
    /[\\:]/.test(path) ||
    path.split('/').some(part => !part || part === '.' || part === '..')
  )
    return null
  return path
}
