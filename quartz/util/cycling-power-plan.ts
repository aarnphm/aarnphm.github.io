interface Course {
  distanceM: number
  profile: readonly number[]
  aidM: readonly number[]
  laps: number | null
}

export const CYCLING_DEFAULTS = {
  airDensity: 1.225,
  efficiencyPct: 97,
  headwindKph: 0,
  stopSeconds: 0,
  fullGradePct: 3,
}

export type CyclingPlanInput = Partial<typeof CYCLING_DEFAULTS> & {
  massKg: number
  cda: number
  crr: number
  hillPct: number
} & ({ watts: number } | { timeS: number })

export interface CyclingPlanSegment {
  startM: number
  endM: number
  watts: number
  timeS: number
  elapsedS: number
  grade: number
}

export interface CyclingPlan {
  movingTimeS: number
  stopSeconds: number
  watts: number
  timeS: number
  segments: CyclingPlanSegment[]
  splits: CyclingPlanSegment[]
}

const restricted = (n: number, min: number, max: number) =>
  Number.isFinite(n) && n >= min && n <= max
const MAX_WATTS = 2000
const GRAVITY = 9.81

// Above coasting speed, resistance is positive and increases with ground speed.
// A tailwind can push the rider even when airspeed is negative.
const speed = (wheelWatts: number, resistance: number, drag: number, wind: number) => {
  let low = 0
  let high =
    Math.max(0, -wind) + Math.sqrt(Math.max(0, -resistance / drag)) + Math.cbrt(wheelWatts / drag)
  for (let i = 0; i < 44; i++) {
    const v = (low + high) / 2
    const air = v + wind
    if (v * (drag * air * Math.abs(air) + resistance) < wheelWatts) low = v
    else high = v
  }
  return (low + high) / 2
}

function splitAt(
  segments: CyclingPlanSegment[],
  ends: number[],
  stopSeconds: number,
): CyclingPlanSegment[] {
  let startM = 0,
    elapsedS = 0,
    index = 0
  return ends.map((endM, i) => {
    let energyJ = 0,
      timeS = 0,
      riseM = 0
    while (index < segments.length) {
      const segment = segments[index]
      const length = Math.min(endM, segment.endM) - Math.max(startM, segment.startM)
      const seconds = (segment.timeS * length) / (segment.endM - segment.startM)
      energyJ += seconds * segment.watts
      timeS += seconds
      riseM += length * segment.grade
      if (segment.endM > endM) break
      index++
      if (segment.endM === endM) break
    }
    const duration = timeS + (i < ends.length - 1 ? stopSeconds : 0)
    elapsedS += duration
    const split = {
      startM,
      endM,
      timeS: duration,
      elapsedS,
      watts: energyJ / timeS,
      grade: riseM / (endM - startM),
    }
    startM = endM
    return split
  })
}

/** Constant crank power within each equal-distance elevation interval. Aid
 * stations take precedence over laps; both refer to the entire plotted route. */
export function solveCyclingPlan(course: Course, input: CyclingPlanInput): CyclingPlan | null {
  const { distanceM, profile } = course
  const { massKg, cda, crr, hillPct } = input
  const { airDensity, efficiencyPct, headwindKph, stopSeconds, fullGradePct } = {
    ...CYCLING_DEFAULTS,
    ...input,
  }
  if (
    !Number.isFinite(airDensity) ||
    airDensity <= 0 ||
    !restricted(efficiencyPct, Number.MIN_VALUE, 100) ||
    !Number.isFinite(headwindKph) ||
    !Number.isFinite(stopSeconds) ||
    stopSeconds < 0 ||
    !Number.isFinite(fullGradePct) ||
    fullGradePct <= 0 ||
    !restricted(distanceM, 1, 2e6) ||
    profile.length < 2 ||
    !profile.every(Number.isFinite) ||
    !restricted(massKg, 1, 500) ||
    !restricted(cda, 0.01, 2) ||
    !restricted(crr, 0, 0.15) ||
    !restricted(hillPct, 0, 30)
  )
    return null
  if (
    'watts' in input
      ? !restricted(input.watts, 1, MAX_WATTS)
      : !restricted(input.timeS, 1, 7 * 86400)
  )
    return null
  const ends = [...new Set(course.aidM.filter(m => m > 0 && m < distanceM))].sort((a, b) => a - b)
  if (!ends.length) {
    const count = course.laps ?? 4
    if (!Number.isInteger(count) || !restricted(count, 1, 1000)) return null
    for (let i = 1; i < count; i++) ends.push((distanceM * i) / count)
  }
  ends.push(distanceM)
  const stopped = (ends.length - 1) * stopSeconds
  if ('timeS' in input && input.timeS <= stopped) return null
  const wind = headwindKph / 3.6
  const step = distanceM / (profile.length - 1)
  const drag = (airDensity * cda) / 2
  const terrain = profile.slice(1).map((alt, i) => {
    const grade = (alt - profile[i]) / step
    const weight = 1 + (hillPct / 100) * Math.max(-1, Math.min(1, (grade * 100) / fullGradePct))
    const resistance = (massKg * GRAVITY * (grade + crr)) / Math.hypot(1, grade)
    return { grade, weight, resistance }
  })
  if (terrain.some(({ grade }) => Math.abs(grade) > 1)) return null

  const atPower = (base: number, segments?: CyclingPlanSegment[]) => {
    let timeS = 0,
      energyJ = 0
    for (const [i, leg] of terrain.entries()) {
      const watts = base * leg.weight
      const seconds = step / speed(watts * (efficiencyPct / 100), leg.resistance, drag, wind)
      timeS += seconds
      energyJ += watts * seconds
      segments?.push({
        startM: i * step,
        endM: i === terrain.length - 1 ? distanceM : (i + 1) * step,
        watts,
        timeS: seconds,
        elapsedS: timeS,
        grade: leg.grade,
      })
    }
    return { watts: energyJ / timeS, timeS }
  }
  // Scale all terrain targets together. Average power must be weighted by
  // time, which itself changes with the power assigned to each gradient.
  let low = 0,
    high = MAX_WATTS / (1 - hillPct / 100)
  const belowTarget = (base: number) => {
    const plan = atPower(base)
    return 'watts' in input ? plan.watts < input.watts : plan.timeS + stopped > input.timeS
  }
  // Power always fits this bracket. Its weighted mean can round just below
  // the endpoint, so only check reachability for a requested split.
  if ('timeS' in input && (!belowTarget(1e-9) || belowTarget(high))) return null
  for (let i = 0; i < 42; i++) {
    const mid = (low + high) / 2
    if (belowTarget(mid)) low = mid
    else high = mid
  }
  const segments: CyclingPlanSegment[] = []
  const plan = atPower((low + high) / 2, segments)
  if (!Number.isFinite(plan.timeS) || !restricted(plan.watts, 1 - 1e-7, MAX_WATTS + 1e-7))
    return null
  const timeS = plan.timeS + stopped
  if (!Number.isFinite(timeS)) return null
  return {
    watts: plan.watts,
    timeS,
    movingTimeS: plan.timeS,
    stopSeconds,
    segments,
    splits: splitAt(segments, ends, stopSeconds),
  }
}

export function cyclingElapsedAt(plan: CyclingPlan, distanceM: number): number {
  if (distanceM <= 0) return 0
  const splitIndex = plan.splits.findIndex(s => distanceM <= s.endM)
  if (splitIndex < 0) return plan.timeS
  const split = plan.splits[splitIndex]
  if (split.endM === distanceM) return split.elapsedS
  const segment = plan.segments.find(s => distanceM <= s.endM)!
  const remaining = (segment.endM - distanceM) / (segment.endM - segment.startM)
  return segment.elapsedS - remaining * segment.timeS + splitIndex * plan.stopSeconds
}
