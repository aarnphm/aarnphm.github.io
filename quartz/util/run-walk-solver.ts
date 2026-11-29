// One linear equation ties a run/rest race together. With run share f = t_r / (t_r + t_w),
// D = T · (f·v_r + (1 − f)·v_w). Pin any three of finish, run speed, rest speed and rest length;
// the fourth follows. The race is treated as a continuous mix of the two speeds, so a final
// partial cycle is spread evenly instead of falling on a run or a rest segment.

export type RunWalkUnknown = 'finish' | 'run' | 'rest' | 'restTime'

export interface RunWalkInput {
  distanceM: number
  finishSec: number
  /** Run segment length per cycle. */
  runSec: number
  /** Rest segment length per cycle; 0 runs the whole way. */
  restSec: number
  runPaceSecKm: number
  restPaceSecKm: number
}

export interface RunWalkSolution extends RunWalkInput {
  ok: true
  evenPaceSecKm: number
  runShare: number
  cycles: number
  restDistanceM: number
  /** How much faster the run segments go than even pace, as a speed ratio minus one. */
  runCost: number
}

export type RunWalkResult = RunWalkSolution | { ok: false; reason: string }

const positive = (value: number): boolean => Number.isFinite(value) && value > 0

const fail = (reason: string): RunWalkResult => ({ ok: false, reason })

export const solveRunWalk = (unknown: RunWalkUnknown, input: RunWalkInput): RunWalkResult => {
  const { distanceM: d, runSec: tr } = input
  if (!positive(d) || !positive(tr)) return fail('needs a distance and a run segment')
  let { finishSec: t, restSec: tw, runPaceSecKm: pr, restPaceSecKm: pw } = input
  if (unknown !== 'restTime' && !(Number.isFinite(tw) && tw >= 0))
    return fail('needs a rest segment of 0 or more')
  if (unknown !== 'finish' && !positive(t)) return fail('needs a finish time')
  if (unknown !== 'run' && !positive(pr)) return fail('needs a run pace')
  if (unknown !== 'rest' && (unknown === 'restTime' || tw > 0) && !positive(pw))
    return fail('needs a rest pace')
  const vr = 1000 / pr
  const vw = tw > 0 || unknown === 'restTime' ? 1000 / pw : 0
  const f = tr / (tr + tw)
  const even = d / t

  switch (unknown) {
    case 'finish':
      t = d / (f * vr + (1 - f) * vw)
      break
    case 'run': {
      const speed = (even - (1 - f) * vw) / f
      if (!positive(speed)) return fail('the rest segments alone cover the distance')
      pr = 1000 / speed
      break
    }
    case 'rest': {
      if (tw <= 0) return fail('there is no rest segment to solve')
      const speed = (even - f * vr) / (1 - f)
      if (!positive(speed)) return fail('the run segments alone already make the target')
      if (speed > vr) return fail('the rest would have to be faster than the run')
      pw = 1000 / speed
      break
    }
    case 'restTime': {
      if (even > vr) return fail('the target is faster than the run pace')
      if (even <= vw) return fail('the rest pace alone makes the target')
      tw = (tr * (vr - even)) / (even - vw)
      break
    }
  }

  const share = tr / (tr + tw)
  const evenSpeed = d / t
  const runSpeed = 1000 / pr
  return {
    ok: true,
    distanceM: d,
    finishSec: t,
    runSec: tr,
    restSec: tw,
    runPaceSecKm: pr,
    restPaceSecKm: pw,
    evenPaceSecKm: 1000 / evenSpeed,
    runShare: share,
    cycles: t / (tr + tw),
    restDistanceM: tw > 0 ? (1 - share) * t * (1000 / pw) : 0,
    runCost: runSpeed / evenSpeed - 1,
  }
}

/**
 * The most rest per cycle that still makes the finish when the run segments may go no faster than
 * `capSecKm`: the vertex of max t_w subject to v_r ≤ v_cap and T ≤ target. Null when even pace
 * already needs the cap or the rest pace makes the target by itself.
 */
export const maxRestAtCap = (
  solution: RunWalkSolution,
  capSecKm: number,
  restPaceSecKm = solution.restPaceSecKm,
): number | null => {
  if (!positive(capSecKm) || !positive(restPaceSecKm)) return null
  const cap = 1000 / capSecKm
  const even = 1000 / solution.evenPaceSecKm
  const rest = 1000 / restPaceSecKm
  if (even >= cap || even <= rest) return null
  return (solution.runSec * (cap - even)) / (even - rest)
}

export type RunWalkFieldKind = 'distance' | 'time' | 'pace'

const MI_M = 1609.344

const clock = (sec: number): string => {
  const t = Math.max(0, Math.round(sec))
  const h = Math.floor(t / 3600)
  const m = Math.floor((t % 3600) / 60)
  const s = String(t % 60).padStart(2, '0')
  return h > 0 ? `${h}:${String(m).padStart(2, '0')}:${s}` : `${m}:${s}`
}

/** Distances in metres, times in seconds and paces in s/km, shown per mile when imperial. */
export const formatRunWalkField = (
  kind: RunWalkFieldKind,
  value: number,
  imperial: boolean,
): string => {
  if (!Number.isFinite(value)) return ''
  if (kind === 'distance') return (value / (imperial ? MI_M : 1000)).toFixed(2)
  return clock(kind === 'pace' ? (value * (imperial ? MI_M : 1000)) / 1000 : value)
}

/** NaN for text that is no value of its kind; `0` and `0:00` are valid times. */
export const parseRunWalkField = (
  kind: RunWalkFieldKind,
  text: string,
  imperial: boolean,
): number => {
  const trimmed = text.trim()
  if (kind === 'distance') {
    const value = Number(trimmed)
    return trimmed && value > 0 ? value * (imperial ? MI_M : 1000) : NaN
  }
  const parts = trimmed.split(':')
  if (!trimmed || parts.length > 3 || parts.some(part => !/^\d+(\.\d+)?$/.test(part))) return NaN
  const sec = parts.reduce((total, part) => total * 60 + Number(part), 0)
  if (kind === 'time') return sec
  return sec > 0 ? (sec * 1000) / (imperial ? MI_M : 1000) : NaN
}
