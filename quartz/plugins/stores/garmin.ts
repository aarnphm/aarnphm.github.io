import type { SwimLocation, SwimStroke } from './apple'
import type { GarminHealthDay } from './garmin-health'
import type { GarminSleepDateRange, GarminSleepSummary } from './garmin-sleep'
export type { GarminSleepRespirationSample, GarminSleepSummary } from './garmin-sleep'
import type { ActivityKind, RawStravaActivity } from './strava'

const START_TOLERANCE_MS = 20 * 60 * 1000
const DISTANCE_TOLERANCE_RATIO = 0.08
const DISTANCE_TOLERANCE_M = 1500
const DURATION_TOLERANCE_RATIO = 0.12
const DURATION_TOLERANCE_S = 10 * 60

export interface GarminFueling {
  caloriesConsumed: number | null
  carbsConsumedG: number | null
  fluidMl: number | null
  carbsRecommendedG: number | null
  fluidRecommendedMl: number | null
  sweatLossMl: number | null
  sourceDevice: string | null
}

export interface GarminMetrics {
  totalCalories: number | null
  metabolicCalories: number | null
  avgHeartRate: number | null
  maxHeartRate: number | null
  avgPower: number | null
  normalizedPower: number | null
  maxPower: number | null
  /** Cycling rpm, running cycles/min, or swim strokes/min. */
  avgCadence: number | null
  totalAscentM: number | null
  totalDescentM: number | null
  totalWorkKJ: number | null
  trainingStressScore: number | null
  intensityFactor: number | null
  aerobicTrainingEffect: number | null
  anaerobicTrainingEffect: number | null
  exerciseLoad: number | null
  trainingEffectLabel: string | null
  aerobicTrainingEffectMessage: string | null
  anaerobicTrainingEffectMessage: string | null
}

export interface GarminRunningDynamicsSummary {
  source: 'garmin'
  averageRespirationRate: number | null
  averageStrideLengthCm: number | null
  averageVerticalRatioPct: number | null
  averageVerticalOscillationCm: number | null
  averageGroundContactBalanceLeftPct: number | null
  averageGroundContactTimeMs: number | null
  averageStepSpeedLossMps: number | null
  averageStepSpeedLossPct: number | null
  impactLoadM: number | null
}

export interface GarminMultisportLeg {
  id: string
  typeKey: string
  startDate: string | null
  elapsedTimeS: number | null
  distanceM: number | null
}

export interface GarminActivity {
  id: string
  name: string | null
  sport: ActivityKind | null
  /** Connect reports cumulative load on child summaries. Keep them inside the session. */
  multisport?: GarminMultisportLeg[]
  startDate: string
  startDateLocal: string
  distanceM: number | null
  movingTimeS: number | null
  elapsedTimeS: number | null
  sourceDevice: string | null
  sourceFile: string | null
  metrics: GarminMetrics
  runningDynamics?: GarminRunningDynamicsSummary | null
  fueling: GarminFueling
}

export interface GarminClimbSegment {
  startDate: string
  endDate: string
  distanceM: number
  durationS: number
  movingTimeS: number | null
  elapsedTimeS: number | null
  elevationGainM: number | null
  elevationLossM: number | null
  startElevationM: number | null
  avgGradePct: number | null
  maxGradePct: number | null
  avgSpeedMps: number | null
  avgHeartRate: number | null
  maxHeartRate: number | null
  avgPower: number | null
  normalizedPower: number | null
  maxPower: number | null
  avgCadence: number | null
  difficulty: string | null
}

export interface GarminStreams {
  time?: number[]
  latlng: [number, number][]
  altitude: number[]
  distance: number[]
  watts?: number[]
  rightBalance?: number[]
  heartrate?: number[]
  cadence?: number[]
  stamina?: number[]
  potentialStamina?: number[]
  respiration?: number[]
  performanceCondition?: (number | null)[]
  strideLengthCm?: (number | null)[]
  verticalRatioPct?: (number | null)[]
  verticalOscillationCm?: (number | null)[]
  groundContactBalanceLeftPct?: (number | null)[]
  groundContactTimeMs?: (number | null)[]
  stepSpeedLossMps?: (number | null)[]
  stepSpeedLossPct?: (number | null)[]
  impactLoadFactor?: (number | null)[]
  muscleOxygenPercent?: number[]
  heatStrainIndex?: number[]
  coreTemperatureC?: number[]
  skinTemperatureC?: number[]
}

export type GarminRunWalkState = 'run' | 'walk' | 'idle'

export interface GarminRunWalkSegment {
  state: GarminRunWalkState
  startElapsedS: number
  endElapsedS: number
}

export interface GarminRunWalkData {
  source: 'garmin'
  elapsedTimeS: number
  runTimeS: number
  walkTimeS: number
  idleTimeS: number
  segments: GarminRunWalkSegment[]
}

export interface GarminSwimLength {
  startElapsedS: number
  endElapsedS: number
  distanceM: number
  durationS: number
  strokeCount: number | null
  strokeTimeS: number | null
  strokeRateSpm: number | null
  stroke: SwimStroke | null
}

export interface GarminSwimLap extends GarminSwimLength {
  averageHeartRate: number | null
  elevationGainM: number | null
}

export interface GarminSwimData {
  location: SwimLocation
  elapsedTimeS: number | null
  activeTimeS: number | null
  distanceM: number | null
  strokeCount: number | null
  strokeRateSpm: number | null
  poolLengthM: number | null
  laps: GarminSwimLap[]
  lengths: GarminSwimLength[]
}

export interface GarminGearShift {
  timestamp: string
  frontGearNum: number
  frontTeeth: number
  rearGearNum: number
  rearTeeth: number
}

export type GarminRiderPosition = 'seated' | 'standing'

export interface GarminRiderPositionChange {
  elapsedS: number
  distanceM: number
  position: GarminRiderPosition
}

export interface GarminCyclingDynamics {
  time: number[]
  distance: number[]
  leftPedalSmoothness: (number | null)[]
  rightPedalSmoothness: (number | null)[]
  leftTorqueEffectiveness: (number | null)[]
  rightTorqueEffectiveness: (number | null)[]
  leftPowerPhaseStart: (number | null)[]
  leftPowerPhaseEnd: (number | null)[]
  rightPowerPhaseStart: (number | null)[]
  rightPowerPhaseEnd: (number | null)[]
  positionChanges: GarminRiderPositionChange[]
  seatedTimeS: number | null
  standingTimeS: number | null
}

export interface GarminFitTrainingEffect {
  aerobic: number | null
  anaerobic: number | null
}

export interface GarminActivityMatch {
  activity: GarminActivity
  score: number
  startDiffMs: number
  distanceDiffM: number | null
  durationDiffS: number | null
}

export interface GarminVo2Day {
  date: string
  generic: number | null
  cycling: number | null
}

export interface GarminLactateThresholdValue {
  value: number
  date: string
}

export interface GarminRunningLactateThreshold {
  speedMps: GarminLactateThresholdValue | null
  heartRateBpm: GarminLactateThresholdValue | null
  history?: { speedMps: GarminLactateThresholdValue[]; heartRateBpm: GarminLactateThresholdValue[] }
}

export interface GarminWeightSample {
  ts: number
  date: string
  weightKg: number | null
  bmi: number | null
  bodyFatPct: number | null
  bodyWaterPct: number | null
  muscleMassKg: number | null
  boneMassKg: number | null
}

export interface GarminCache {
  version?: number
  lastSync: number
  activities: Record<string, GarminActivity>
  streams?: Record<string, GarminStreams>
  gearShifts?: Record<string, GarminGearShift[]>
  cyclingDynamics?: Record<string, GarminCyclingDynamics>
  fitTrainingEffects?: Record<string, GarminFitTrainingEffect>
  swims?: Record<string, GarminSwimData>
  climbs?: Record<string, GarminClimbSegment[]>
  runWalks?: Record<string, GarminRunWalkData>
  vo2max?: Record<string, GarminVo2Day>
  runningLactateThreshold?: GarminRunningLactateThreshold | null
  lactateThresholdLastSync?: number
  weight?: GarminWeightSample[]
  sleep?: Record<string, GarminSleepSummary>
  sleepLastSync?: number
  /** Successfully checked date ranges, including confirmed absence. */
  sleepCoverage?: GarminSleepDateRange[]
  health?: Record<string, GarminHealthDay>
  healthLastSync?: number
}

export function emptyGarminMetrics(): GarminMetrics {
  return {
    totalCalories: null,
    metabolicCalories: null,
    avgHeartRate: null,
    maxHeartRate: null,
    avgPower: null,
    normalizedPower: null,
    maxPower: null,
    avgCadence: null,
    totalAscentM: null,
    totalDescentM: null,
    totalWorkKJ: null,
    trainingStressScore: null,
    intensityFactor: null,
    aerobicTrainingEffect: null,
    anaerobicTrainingEffect: null,
    exerciseLoad: null,
    trainingEffectLabel: null,
    aerobicTrainingEffectMessage: null,
    anaerobicTrainingEffectMessage: null,
  }
}

export function emptyGarminFueling(sourceDevice: string | null = null): GarminFueling {
  return {
    caloriesConsumed: null,
    carbsConsumedG: null,
    fluidMl: null,
    carbsRecommendedG: null,
    fluidRecommendedMl: null,
    sweatLossMl: null,
    sourceDevice,
  }
}

export function hasGarminFueling(fueling: GarminFueling): boolean {
  return (
    fueling.caloriesConsumed != null ||
    fueling.carbsConsumedG != null ||
    fueling.fluidMl != null ||
    fueling.carbsRecommendedG != null ||
    fueling.fluidRecommendedMl != null ||
    fueling.sweatLossMl != null
  )
}

export function hasGarminMetrics(metrics: GarminMetrics): boolean {
  return Object.values(metrics).some(value => value != null)
}

export function hasGarminHeartRate(activity: GarminActivity, cache: GarminCache | null): boolean {
  if (activity.metrics.avgHeartRate != null || activity.metrics.maxHeartRate != null) return true
  return cache?.streams?.[activity.id]?.heartrate?.some(value => value > 0) ?? false
}

export function normalizeGarminSport(value: string | null | undefined): ActivityKind | null {
  if (!value) return null
  const sport = value.toLowerCase()
  if (sport.includes('swim')) return 'swim'
  if (
    sport.includes('bike') ||
    sport.includes('biking') ||
    sport.includes('cycling') ||
    sport.includes('ride')
  )
    return 'bike'
  if (sport.includes('run')) return 'run'
  if (sport.includes('hik') || sport.includes('mountaineer')) return 'hike'
  if (sport.includes('walk')) return 'walk'
  return null
}

function positive(value: number | null | undefined): number | null {
  return value != null && Number.isFinite(value) && value > 0 ? value : null
}

function distanceDiffM(stravaDistanceM: number, garminDistanceM: number | null): number | null {
  const distance = positive(garminDistanceM)
  if (distance == null || stravaDistanceM <= 0) return 0
  return Math.abs(distance - stravaDistanceM)
}

function distanceScore(stravaDistanceM: number, garminDistanceM: number | null): number | null {
  const diff = distanceDiffM(stravaDistanceM, garminDistanceM)
  if (diff == null) return null
  if (diff === 0) return 0
  const ratio = diff / stravaDistanceM
  if (diff > DISTANCE_TOLERANCE_M && ratio > DISTANCE_TOLERANCE_RATIO) return null
  return ratio * 100
}

function durationDiffS(strava: RawStravaActivity, garmin: GarminActivity): number {
  const candidates = [positive(garmin.movingTimeS), positive(garmin.elapsedTimeS)].filter(
    (value): value is number => value != null,
  )
  if (candidates.length === 0) return 0
  return Math.min(
    ...candidates.flatMap(value => [
      Math.abs(value - strava.movingTime),
      Math.abs(value - strava.elapsedTime),
    ]),
  )
}

function durationScore(strava: RawStravaActivity, garmin: GarminActivity): number | null {
  const diff = durationDiffS(strava, garmin)
  const tolerance = Math.max(DURATION_TOLERANCE_S, strava.elapsedTime * DURATION_TOLERANCE_RATIO)
  if (diff > tolerance) return null
  return diff / 60
}

function withDevice(fueling: GarminFueling, sourceDevice: string | null): GarminFueling {
  return { ...fueling, sourceDevice: fueling.sourceDevice ?? sourceDevice }
}

function matchesGarminSport(activitySport: ActivityKind | null, sport: ActivityKind): boolean {
  return (
    activitySport == null ||
    activitySport === sport ||
    (sport === 'hike' && activitySport === 'walk')
  )
}

export function matchGarminActivity(
  strava: RawStravaActivity,
  sport: ActivityKind,
  cache: GarminCache | null,
  activityId?: number | null,
): GarminActivityMatch | null {
  if (!cache) return null
  const stravaStart = Date.parse(strava.startDate)
  if (!Number.isFinite(stravaStart)) return null

  if (activityId != null) {
    const activity =
      cache.activities[`connect:${activityId}`] ?? cache.activities[String(activityId)]
    if (!activity || activity.multisport || !matchesGarminSport(activity.sport, sport)) return null
    const garminStart = Date.parse(activity.startDate)
    const startDiffMs = Math.abs(garminStart - stravaStart)
    if (!Number.isFinite(startDiffMs)) return null
    const stravaDuration = positive(strava.elapsedTime) ?? positive(strava.movingTime)
    const garminDuration = positive(activity.elapsedTimeS) ?? positive(activity.movingTimeS)
    const overlaps =
      stravaDuration != null &&
      garminDuration != null &&
      garminStart < stravaStart + stravaDuration * 1000 &&
      stravaStart < garminStart + garminDuration * 1000
    // An explicit link can identify a companion recording started partway through the activity.
    if (startDiffMs > START_TOLERANCE_MS && !overlaps) return null
    return {
      activity,
      score: startDiffMs / 60_000,
      startDiffMs,
      distanceDiffM: distanceDiffM(strava.distance, activity.distanceM),
      durationDiffS: durationDiffS(strava, activity),
    }
  }

  let best: { score: number; activity: GarminActivity } | null = null
  for (const activity of Object.values(cache.activities)) {
    if (activity.multisport || !matchesGarminSport(activity.sport, sport)) continue
    if (sport === 'strength' && positive(activity.distanceM) != null) continue
    const garminStart = Date.parse(activity.startDate)
    if (!Number.isFinite(garminStart)) continue
    const startDiff = Math.abs(garminStart - stravaStart)
    if (startDiff > START_TOLERANCE_MS) continue
    // Stationary recordings have no distance signal. Require one matching clock and duration.
    if (sport === 'sauna') {
      const duration = positive(activity.elapsedTimeS) ?? positive(activity.movingTimeS)
      if (
        startDiff > 60_000 ||
        !duration ||
        Math.abs(duration - strava.elapsedTime) > 60 ||
        (activity.distanceM ?? 0) > 100
      )
        continue
      if (best) return null
    }

    const dScore = distanceScore(strava.distance, activity.distanceM)
    if (dScore == null) continue
    const tScore = durationScore(strava, activity)
    if (tScore == null) continue

    const score = startDiff / 60_000 + dScore + tScore
    if (!best || score < best.score) best = { score, activity }
  }

  if (!best) return null
  return {
    activity: best.activity,
    score: best.score,
    startDiffMs: Math.abs(Date.parse(best.activity.startDate) - stravaStart),
    distanceDiffM: distanceDiffM(strava.distance, best.activity.distanceM),
    durationDiffS: durationDiffS(strava, best.activity),
  }
}

function hasTrainingEffect(metrics: GarminMetrics): boolean {
  return (
    metrics.aerobicTrainingEffect != null ||
    metrics.anaerobicTrainingEffect != null ||
    metrics.exerciseLoad != null ||
    metrics.trainingEffectLabel != null ||
    metrics.aerobicTrainingEffectMessage != null ||
    metrics.anaerobicTrainingEffectMessage != null
  )
}

function matchingActivityName(stravaName: string, garminName: string | null): boolean {
  if (!garminName) return false
  const strava = stravaName.trim().toLocaleLowerCase()
  const garmin = garminName.trim().toLocaleLowerCase()
  if (strava.length < 8 || garmin.length < 8) return strava === garmin
  return strava.startsWith(garmin) || garmin.startsWith(strava)
}

export function matchGarminTrainingEffectActivity(
  strava: RawStravaActivity,
  sport: ActivityKind,
  cache: GarminCache | null,
  primary: GarminActivityMatch | null,
): GarminActivityMatch | null {
  if (!cache) return null
  if (sport === 'sauna' || (primary && hasTrainingEffect(primary.activity.metrics))) return primary
  const stravaStart = Date.parse(strava.startDate)
  if (!Number.isFinite(stravaStart)) return null

  let best: { score: number; activity: GarminActivity } | null = null
  for (const activity of Object.values(cache.activities)) {
    if (activity.multisport || (activity.sport != null && activity.sport !== sport)) continue
    if (!hasTrainingEffect(activity.metrics)) continue
    if (!matchingActivityName(strava.name, activity.name)) continue
    const garminStart = Date.parse(activity.startDate)
    if (!Number.isFinite(garminStart)) continue
    const startDiff = Math.abs(garminStart - stravaStart)
    if (startDiff > START_TOLERANCE_MS) continue
    const score = startDiff / 60_000
    if (!best || score < best.score) best = { score, activity }
  }

  if (!best) return null
  return {
    activity: best.activity,
    score: best.score,
    startDiffMs: Math.abs(Date.parse(best.activity.startDate) - stravaStart),
    distanceDiffM: distanceDiffM(strava.distance, best.activity.distanceM),
    durationDiffS: durationDiffS(strava, best.activity),
  }
}

export function matchGarminHeartRateActivity(
  strava: RawStravaActivity,
  sport: ActivityKind,
  cache: GarminCache | null,
): GarminActivityMatch | null {
  if (sport !== 'run' || !cache) return null
  const stravaStart = Date.parse(strava.startDate)
  if (!Number.isFinite(stravaStart)) return null

  let best: { score: number; activity: GarminActivity } | null = null
  for (const activity of Object.values(cache.activities)) {
    if (activity.sport !== 'run') continue
    if (!hasGarminHeartRate(activity, cache)) continue
    const garminStart = Date.parse(activity.startDate)
    if (!Number.isFinite(garminStart)) continue
    const startDiff = Math.abs(garminStart - stravaStart)
    if (startDiff > START_TOLERANCE_MS) continue
    const score = startDiff / 60_000 + durationDiffS(strava, activity) / 60
    if (!best || score < best.score) best = { score, activity }
  }

  if (!best) return null
  return {
    activity: best.activity,
    score: best.score,
    startDiffMs: Math.abs(Date.parse(best.activity.startDate) - stravaStart),
    distanceDiffM: distanceDiffM(strava.distance, best.activity.distanceM),
    durationDiffS: durationDiffS(strava, best.activity),
  }
}

export function matchGarminFueling(
  strava: RawStravaActivity,
  sport: ActivityKind,
  cache: GarminCache | null,
): GarminFueling | null {
  const match = matchGarminActivity(strava, sport, cache)
  if (!match || !hasGarminFueling(match.activity.fueling)) return null
  return withDevice(match.activity.fueling, match.activity.sourceDevice)
}
