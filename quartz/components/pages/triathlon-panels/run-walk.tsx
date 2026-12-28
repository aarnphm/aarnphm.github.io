import type { ComponentChildren } from 'preact'
import type { TriathlonRenderData } from '../../triathlon/render-data'
import { InlineMath } from '../../../util/math-text'
import { raceProjectionSpec } from '../../../util/race-projection'
import {
  formatRunWalkField,
  solveRunWalk,
  type RunWalkFieldKind,
  type RunWalkInput,
  type RunWalkUnknown,
} from '../../../util/run-walk-solver'

export interface RunWalkRace {
  key: string
  label: string
  date: string | null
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

const DISTANCES: readonly RunWalkRace[] = [
  ['5k', 5000],
  ['10k', 10000],
  ['half', 21097.5],
  ['marathon', 42195],
].map(([label, distanceM]) => ({
  key: `d-${label}`,
  label: String(label),
  date: null,
  distanceM: Number(distanceM),
  penaltyPct: 0,
}))

/** Upcoming triathlons and running races with a run leg, then the plain road distances. */
export const runWalkRaces = (
  renderData: TriathlonRenderData | undefined,
  today = new Date().toISOString().slice(0, 10),
): RunWalkRace[] => {
  const races: RunWalkRace[] = []
  for (const calendar of renderData?.calendars ?? [])
    for (const event of calendar.events) {
      if (event.kind !== 'triathlon' && event.kind !== 'running') continue
      if (!event.date || event.date < today) continue
      const spec = raceProjectionSpec(event)
      const run = spec.legs.find(leg => leg.sport === 'run')
      if (!run || !(run.distanceKm > 0)) continue
      races.push({
        key: event.id,
        label: `${event.location.split(',')[0].toLowerCase()} ${event.format.toLowerCase()}`,
        date: event.date,
        distanceM: run.distanceKm * 1000,
        penaltyPct: spec.runPenaltyPct,
      })
    }
  races.sort((a, b) => (a.date ?? '').localeCompare(b.date ?? ''))
  return [...races, ...DISTANCES]
}

/** Run-leg estimate before the pace model loads: the calibrated run pace with the leg penalty. */
export const flatModelSec = (race: RunWalkRace, paceSecKm: number): number =>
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

export const RUN_WALK_SOLVE_LABEL: Record<RunWalkUnknown, string> = {
  finish: 'finish',
  run: 'run pace',
  rest: 'rest pace',
  restTime: 'rest for',
}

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

const SelectorRow = ({ label, children }: { label: string; children: ComponentChildren }) => (
  <tr>
    <th scope="row">{label}</th>
    <td>
      <div class="tri-rw-inst" role="group" aria-label={label}>
        {children}
      </div>
    </td>
  </tr>
)

const DIAL_R = 46

export const RunWalkPanel = ({ renderData }: { renderData?: TriathlonRenderData }) => {
  const analytics = renderData?.analytics
  const paceSecKm =
    analytics?.calibration.paces.find(pace => pace.sport === 'run')?.projected ?? 360
  const vThr = analytics?.thresholds.find(item => item.sport === 'run')?.vThr ?? null
  const races = runWalkRaces(renderData)
  const presets = Map.groupBy(races, item => (item.date ? 'race' : 'distance'))
  const race = races[0]
  const pattern = RUN_WALK_PATTERNS[0]
  const unknown: RunWalkUnknown = 'run'
  const input: RunWalkInput = {
    distanceM: race.distanceM,
    finishSec: Math.round(flatModelSec(race, paceSecKm) / 60) * 60,
    runSec: pattern.runSec,
    restSec: pattern.restSec,
    runPaceSecKm: paceSecKm,
    restPaceSecKm: pattern.restPaceSecKm,
  }
  const solved = solveRunWalk(unknown, input)
  const values = solved.ok ? solved : input
  const share = solved.ok ? solved.runShare : 1
  const circumference = 2 * Math.PI * DIAL_R
  return (
    <section
      class="tri-rw"
      aria-labelledby="tri-rw-title"
      data-pace={paceSecKm}
      data-threshold={vThr ? 1000 / vThr : undefined}
      data-unknown={unknown}
    >
      <div class="tri-rw-head">
        <h2 id="tri-rw-title">run / rest solver</h2>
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
        <table class="tri-rw-presets" aria-label="run / rest settings">
          <tbody>
            {Array.from(presets, ([label, options]) => (
              <SelectorRow key={label} label={label}>
                {options.map(item => (
                  <button
                    key={item.key}
                    class={item.date ? 'tri-rw-event' : undefined}
                    type="button"
                    aria-pressed={item === race ? 'true' : 'false'}
                    data-race={item.key}
                    data-distance={item.distanceM}
                    data-penalty={item.penaltyPct}
                    data-model={flatModelSec(item, paceSecKm)}
                    title={item.date ?? undefined}
                  >
                    {item.label}
                  </button>
                ))}
              </SelectorRow>
            ))}
            <SelectorRow label="intervals">
              {RUN_WALK_PATTERNS.map((item, index) => (
                <button
                  key={item.label}
                  type="button"
                  aria-pressed={index === 0 ? 'true' : 'false'}
                  data-run={item.runSec}
                  data-rest={item.restSec}
                  data-rest-pace={item.restPaceSecKm}
                >
                  {item.label}
                </button>
              ))}
            </SelectorRow>
            <SelectorRow label="solve for">
              {Object.entries(RUN_WALK_SOLVE_LABEL).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  data-solve={key}
                  aria-pressed={key === unknown ? 'true' : 'false'}
                >
                  {label}
                </button>
              ))}
            </SelectorRow>
          </tbody>
        </table>
        <div class="tri-rw-fields">
          {RUN_WALK_FIELDS.map(field => {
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
                  inputmode="decimal"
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
          })}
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
