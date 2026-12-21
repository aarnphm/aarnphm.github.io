import type { GarminCache } from '../garmin'
import type { SaunaPhase } from '../tracking'
import type { StravaActivityDetail } from './activity-types'

// Watch laps arrive via Strava. Use the paired Garmin stream for the drop within a
// lap, falling back to Strava's exact boundary samples when Garmin is sparse.
export function inferSaunaPhases(detail: StravaActivityDetail, garmin: GarminCache | null): void {
  const sauna = detail.sauna
  if (!sauna || sauna.lapPhases) return
  const laps = detail.analysisRanges
    .filter(r => r.kind === 'lap' && r.durationS > 0 && r.endElapsedS > r.startElapsedS)
    .sort((a, b) => a.startElapsedS - b.startElapsedS)
  if (laps.length < 2) return
  const match = detail.garmin
  // A manual sauna pin can select a companion watch for training effect and HR.
  const watchId = match?.trainingEffectActivityId ?? match?.activityId
  const stream = watchId ? garmin?.streams?.[watchId] : undefined
  const start = watchId ? (garmin?.activities[watchId]?.startDate ?? match?.startDate) : null
  const offset = start ? (Date.parse(detail.start) - Date.parse(start)) / 1000 : 0
  const drops = laps.map(lap => {
    const change = lap.heartRateChange
    const fallback = change ? change.startBpm - change.endBpm : 0
    if (!stream?.time || !stream.heartrate) return fallback
    let first = -1
    let last = -1
    for (const [index, t] of stream.time.entries()) {
      if (t < lap.startElapsedS + offset || t > lap.endElapsedS + offset) continue
      const bpm = stream.heartrate[index]
      if (!(bpm > 0) || !Number.isFinite(bpm)) continue
      if (first < 0 && t <= lap.startElapsedS + offset + 30) first = index
      if (t >= lap.endElapsedS + offset - 30) last = index
    }
    return first >= 0 && last > first ? stream.heartrate[first] - stream.heartrate[last] : fallback
  })

  // Anchor each round on the long heat lap. A long rest after a plunge can
  // precede another sauna, and the very last break can outlast the heat.
  const heats: number[] = []
  for (const [i, lap] of laps.entries()) {
    const next = laps[i + 1]
    if (lap.durationS < 300) continue
    if (next && i + 2 < laps.length && next.durationS > lap.durationS * 1.5) continue
    const previousHeat = heats.at(-1)
    if (
      previousHeat != null &&
      i - previousHeat === 3 &&
      i + 2 < laps.length &&
      next.durationS >= 300 &&
      laps[i - 1].durationS <= 300
    )
      continue
    if (!next && (lap.durationS < 900 || drops[i] >= 0 || laps[i - 1].durationS >= lap.durationS))
      continue
    if (previousHeat === i - 1) continue
    if (drops[i] >= 25 && lap.durationS < 900) continue
    heats.push(i)
  }
  if (!heats.length) return
  const phases: SaunaPhase[] = laps.map(() => 'break')
  for (const [round, hot] of heats.entries()) {
    phases[hot] = 'hot sauna'
    const end = heats[round + 1] ?? laps.length
    const gap = end - hot - 1
    if (sauna.cooldown === 'natural' || gap === 0 || (end === laps.length && gap === 1)) continue
    // S-B-CP-B is the default. A sharp HR fall identifies a shifted plunge
    // when a break was skipped or split. Keep the terminal S-B intact.
    let plunge = hot + (gap >= 3 ? 2 : 1)
    for (let i = hot + 1; i < end; i++) {
      if (laps[i].durationS <= 300 && drops[i] >= 30 && drops[i] > drops[plunge]) plunge = i
    }
    if (gap === 1 && laps[plunge].durationS < 300 && drops[plunge] < 20) continue
    if (laps[plunge].durationS <= 360 || end < laps.length || drops[plunge] >= 30)
      phases[plunge] = 'cold plunge'
  }
  sauna.lapPhases = phases
  sauna.lapPhaseSource = 'inferred'
}
