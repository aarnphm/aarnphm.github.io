import type { TriathlonRenderData } from '../../triathlon/render-data'
import { InlineMath } from '../../../util/math-text'
import { TRIATHLON_RUN_PENALTY_PCT } from '../../../util/race-projection'
import {
  formatRunWalkField,
  solveRunWalk,
  type RunWalkFieldKind,
  type RunWalkInput,
  type RunWalkUnknown,
} from '../../../util/run-walk-solver'
import { TRI_RACE_DISTANCES } from '../../../util/triathlon-calculator'

export interface RunWalkRace {
  label: string
  distanceM: number
  /** Run-leg slowdown off the bike, as in the calendar's race projection. */
  penaltyPct: number
}

export interface RunWalkPattern {
  label: string
  runSec: number
  restSec: number
  restPaceSecKm: number
}

const WALK_SEC_KM = 625 // 1.6 m/s, the brisk walk the running block assumes
const JOG_SEC_KM = 360

export const RUN_WALK_PATTERNS: readonly RunWalkPattern[] = [
  { label: '3:00 / 0:30 walk', runSec: 180, restSec: 30, restPaceSecKm: WALK_SEC_KM },
  { label: '6:00 / 2:00 walk', runSec: 360, restSec: 120, restPaceSecKm: WALK_SEC_KM },
  { label: '6:00 / 2:00 jog', runSec: 360, restSec: 120, restPaceSecKm: JOG_SEC_KM },
  { label: 'no rest', runSec: 600, restSec: 0, restPaceSecKm: WALK_SEC_KM },
]

// The calculator's preset indices are part of its share URLs. Sort a separate list here.
const FORMAT_ORDER = ['70.3', 'ironman', 't50', 't100', 'olympic', 'sprint']
export const RUN_WALK_RACES: RunWalkRace[] = TRI_RACE_DISTANCES.map(([label, , , runKm]) => ({
  label,
  distanceM: runKm * 1000,
  penaltyPct: TRIATHLON_RUN_PENALTY_PCT,
})).sort((a, b) => FORMAT_ORDER.indexOf(a.label) - FORMAT_ORDER.indexOf(b.label))

export const RUN_WALK_ROAD: RunWalkRace[] = [
  { label: '5k', distanceM: 5000, penaltyPct: 0 },
  { label: '10k', distanceM: 10000, penaltyPct: 0 },
  { label: 'half', distanceM: 21097.5, penaltyPct: 0 },
  { label: 'marathon', distanceM: 42195, penaltyPct: 0 },
]

export const runWalkSplitSec = (race: RunWalkRace, paceSecKm: number): number =>
  (race.distanceM / 1000) * paceSecKm * (1 + race.penaltyPct / 100)

export const RUN_WALK_FIELDS: readonly {
  key: keyof RunWalkInput
  label: string
  kind: RunWalkFieldKind
  solves?: RunWalkUnknown
}[] = [
  { key: 'distanceM', label: 'distance', kind: 'distance' },
  { key: 'finishSec', label: 'finish', kind: 'time', solves: 'finish' },
  { key: 'runSec', label: 'run for', kind: 'time' },
  { key: 'restSec', label: 'rest for', kind: 'time', solves: 'restTime' },
  { key: 'runPaceSecKm', label: 'run pace', kind: 'pace', solves: 'run' },
  { key: 'restPaceSecKm', label: 'rest pace', kind: 'pace', solves: 'rest' },
]

export const isIntervalField = (key: keyof RunWalkInput) =>
  key === 'runSec' || key === 'restSec' || key === 'restPaceSecKm'

const raceFields = RUN_WALK_FIELDS.filter(field => !isIntervalField(field.key))
const intervalFields = RUN_WALK_FIELDS.filter(field => isIntervalField(field.key))

export const RUN_WALK_SOLVERS = RUN_WALK_FIELDS.flatMap(({ label, solves }) =>
  solves ? [{ label, value: solves }] : [],
)
export const DEFAULT_RUN_WALK_SOLVER = RUN_WALK_SOLVERS.find(item => item.value === 'run')!

const unitLabel = (kind: RunWalkFieldKind): { metric: string; imperial: string } | null =>
  kind === 'distance'
    ? { metric: 'km', imperial: 'mi' }
    : kind === 'pace'
      ? { metric: '/km', imperial: '/mi' }
      : null

// Readout rows the client fills; the server leaves them as `–` until the first solve.
export const RUN_WALK_READOUTS: readonly [string, string][] = [
  ['even', 'even pace'],
  ['cost', 'run speed vs average'],
  ['share', 'time running'],
  ['cycles', 'cycles'],
  ['rested', 'distance at rest pace'],
  ['threshold', 'run pace vs threshold'],
  ['vertex', 'max rest at threshold'],
  ['model', 'estimated run split'],
]

const DIAL_R = 46

export const RunWalkPanel = ({ renderData }: { renderData?: TriathlonRenderData }) => {
  const analytics = renderData?.analytics
  const paceSecKm =
    analytics?.calibration.paces.find(pace => pace.sport === 'run')?.projected ?? 360
  const vThr = analytics?.thresholds.find(item => item.sport === 'run')?.vThr ?? null
  const race = RUN_WALK_RACES[0]
  const pattern = RUN_WALK_PATTERNS[0]
  const unknown = DEFAULT_RUN_WALK_SOLVER.value
  const input: RunWalkInput = {
    distanceM: race.distanceM,
    finishSec: Math.round(runWalkSplitSec(race, paceSecKm) / 60) * 60,
    runSec: pattern.runSec,
    restSec: pattern.restSec,
    runPaceSecKm: paceSecKm,
    restPaceSecKm: pattern.restPaceSecKm,
  }
  const solved = solveRunWalk(unknown, input)
  const values = solved.ok ? solved : input
  const share = solved.ok ? solved.runShare : 1
  const circumference = 2 * Math.PI * DIAL_R
  const renderField = (field: (typeof RUN_WALK_FIELDS)[number]) => {
    const unit = unitLabel(field.kind)
    const isSolved = field.solves === unknown
    return (
      <label key={field.key} class="tri-rw-field">
        <span>
          {field.label}
          {unit && (
            <span class="tri-rw-u" data-metric={unit.metric} data-imperial={unit.imperial}>
              {' '}
              {unit.imperial}
            </span>
          )}
        </span>
        <input
          type="text"
          inputMode={field.kind === 'distance' ? 'decimal' : 'text'}
          autocomplete="off"
          spellcheck={false}
          data-field={field.key}
          value={formatRunWalkField(field.kind, values[field.key], true)}
          readOnly={isSolved}
          aria-readonly={isSolved ? 'true' : undefined}
          data-solved={isSolved ? '' : undefined}
        />
      </label>
    )
  }

  return (
    <section
      class="tri-rw"
      aria-labelledby="tri-rw-title"
      data-pace={paceSecKm}
      data-threshold={vThr ? 1000 / vThr : undefined}
    >
      <div class="tri-rw-head">
        <h2 id="tri-rw-title">run / walk</h2>
        <div
          class="tri-rw-eq"
          role="math"
          aria-label="Distance = finish time × (f × run speed + (1 − f) × rest speed). f = run time ÷ (run time + rest time)."
        >
          <InlineMath
            className="tri-math"
            tex="D = T\bigl(f v_{\mathrm{run}} + (1-f) v_{\mathrm{rest}}\bigr)"
          />
          <InlineMath
            className="tri-math"
            tex="f = \dfrac{t_{\mathrm{run}}}{t_{\mathrm{run}} + t_{\mathrm{rest}}}"
          />
        </div>
      </div>
      <div class="tri-rw-controls">
        <table class="tri-hp-tally tri-rw-presets" aria-label="run / walk settings">
          <tbody>
            <tr>
              <th scope="row">race</th>
              <td id="tri-rw-race">{race.label}</td>
            </tr>
            <tr>
              <th scope="row">intervals</th>
              <td id="tri-rw-intervals">{pattern.label}</td>
            </tr>
            <tr>
              <th scope="row">solve for</th>
              <td id="tri-rw-solve">{DEFAULT_RUN_WALK_SOLVER.label}</td>
            </tr>
          </tbody>
        </table>
        <div class="tri-rw-groups">
          <fieldset>
            <legend>race target</legend>
            {raceFields.map(renderField)}
          </fieldset>
          <fieldset aria-labelledby="tri-rw-interval-title" aria-describedby="tri-rw-format">
            <legend>
              <span id="tri-rw-interval-title">intervals</span>
              <span class="tri-rw-format" id="tri-rw-format">
                mm:ss or seconds
              </span>
            </legend>
            {intervalFields.map(renderField)}
          </fieldset>
        </div>
      </div>
      <p class="tri-rw-status" role="status" aria-live="polite" />
      <div class="tri-rw-summary">
        <figure class="tri-rw-dial">
          <svg viewBox="0 0 120 120" aria-hidden="true">
            <circle class="tri-rw-rest" cx="60" cy="60" r={DIAL_R} />
            <circle
              class="tri-rw-run"
              cx="60"
              cy="60"
              r={DIAL_R}
              stroke-dasharray={`${(share * circumference).toFixed(2)} ${circumference.toFixed(2)}`}
            />
          </svg>
          <figcaption>
            <span class="tri-rw-cycle">
              {formatRunWalkField('time', input.runSec, true)} /{' '}
              {formatRunWalkField('time', input.restSec, true)}
            </span>
            <span class="tri-rw-per">one cycle</span>
          </figcaption>
          <div class="tri-rw-key">
            <span class="is-run">run</span>
            <span class="is-rest">rest</span>
          </div>
        </figure>
        <dl class="tri-rw-out">
          {RUN_WALK_READOUTS.map(([key, label]) => (
            <div key={key}>
              <dt>{label}</dt>
              <dd data-out={key}>–</dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  )
}
