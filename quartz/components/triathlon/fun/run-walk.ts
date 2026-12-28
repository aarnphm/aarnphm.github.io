import type { PaceRuntime } from '../tools/pace-runtime'
import {
  formatRunWalkField,
  maxRestAtCap,
  parseRunWalkField,
  solveRunWalk,
  type RunWalkInput,
  type RunWalkResult,
  type RunWalkUnknown,
} from '../../../util/run-walk-solver'
import { buildSelect, type SelectGroup } from '../../controls/select'
import {
  DEFAULT_RUN_WALK_SOLVER,
  RUN_WALK_FIELDS,
  RUN_WALK_PATTERNS,
  RUN_WALK_RACES,
  RUN_WALK_ROAD,
  RUN_WALK_SOLVERS,
  runWalkSplitSec,
  type RunWalkPattern,
  type RunWalkRace,
} from '../../pages/triathlon-panels/run-walk'

const SOLVED_FIELD: Record<RunWalkUnknown, keyof RunWalkInput> = {
  finish: 'finishSec',
  run: 'runPaceSecKm',
  rest: 'restPaceSecKm',
  restTime: 'restSec',
}

const pct = (value: number): string => `${(value * 100).toFixed(1)}%`

// Fills the run / rest solver under the High Park panel (markup: pages/triathlon-panels/run-walk.tsx).
export const setupRunWalkSolver = (
  root: HTMLElement,
  options: { imperial: () => boolean; pace: PaceRuntime },
): (() => void) | null => {
  const panel = root.querySelector<HTMLElement>('.tri-rw')
  if (!panel) return null
  const raceCell = panel.querySelector<HTMLElement>('#tri-rw-race')
  const intervalCell = panel.querySelector<HTMLElement>('#tri-rw-intervals')
  const solveCell = panel.querySelector<HTMLElement>('#tri-rw-solve')
  if (!raceCell || !intervalCell || !solveCell) return null
  const controller = new AbortController()
  const { signal } = controller
  const inputs = new Map<keyof RunWalkInput, HTMLInputElement>()
  for (const field of RUN_WALK_FIELDS) {
    const input = panel.querySelector<HTMLInputElement>(`input[data-field="${field.key}"]`)
    if (input) inputs.set(field.key, input)
  }
  const field = (key: keyof RunWalkInput) => RUN_WALK_FIELDS.find(item => item.key === key)!
  const kind = (key: keyof RunWalkInput) => field(key).kind
  const label = (key: keyof RunWalkInput) => field(key).label
  const runArc = panel.querySelector<SVGCircleElement>('.tri-rw-run')
  const cycle = panel.querySelector<HTMLElement>('.tri-rw-cycle')
  const status = panel.querySelector<HTMLElement>('.tri-rw-status')
  const out = (key: string) => panel.querySelector<HTMLElement>(`[data-out="${key}"]`)
  const thresholdSecKm = Number(panel.dataset.threshold) || null

  let unknown = DEFAULT_RUN_WALK_SOLVER.value
  let race: RunWalkRace | null = RUN_WALK_RACES[0]
  let finishEdited = false
  const pattern = RUN_WALK_PATTERNS[0]
  const paceSecKm = Number(panel.dataset.pace)
  const forecasts = new Map<number, number>()
  const modelSplit = () =>
    race ? runWalkSplitSec(race, forecasts.get(race.distanceM) ?? paceSecKm) : 0
  const state: RunWalkInput = {
    distanceM: race.distanceM,
    finishSec: parseRunWalkField('time', inputs.get('finishSec')?.value ?? '', true),
    runSec: pattern.runSec,
    restSec: pattern.restSec,
    runPaceSecKm: paceSecKm,
    restPaceSecKm: pattern.restPaceSecKm,
  }
  let result: RunWalkResult = solveRunWalk(unknown, state)

  const paceText = (secKm: number, imperial: boolean) =>
    `${formatRunWalkField('pace', secKm, imperial)}${imperial ? '/mi' : '/km'}`

  const write = (skip?: HTMLInputElement) => {
    const imperial = options.imperial()
    for (const [key, input] of inputs) {
      const solved = SOLVED_FIELD[unknown] === key
      input.readOnly = solved
      input.toggleAttribute('data-solved', solved)
      if (solved) input.setAttribute('aria-readonly', 'true')
      else input.removeAttribute('aria-readonly')
      if (input === skip) continue
      input.removeAttribute('aria-invalid')
      input.value = solved && !result.ok ? '–' : formatRunWalkField(kind(key), state[key], imperial)
    }
    for (const unit of panel.querySelectorAll<HTMLElement>('.tri-rw-u'))
      unit.textContent = ` ${imperial ? unit.dataset.imperial : unit.dataset.metric}`
    const model = modelSplit()
    const modelOut = out('model')
    if (modelOut) {
      modelOut.textContent = model > 0 ? formatRunWalkField('time', model, true) : '–'
      if (race)
        modelOut.dataset.modelSource = forecasts.has(race.distanceM) ? 'pace-model' : 'calibration'
      else delete modelOut.dataset.modelSource
    }
    if (status) status.textContent = result.ok ? '' : result.reason
    if (!result.ok) {
      for (const key of ['even', 'cost', 'share', 'cycles', 'rested', 'threshold', 'vertex']) {
        const cell = out(key)
        if (cell) cell.textContent = '–'
      }
      return
    }
    const r = result
    const share = r.runShare
    if (runArc) {
      const circumference = 2 * Math.PI * Number(runArc.getAttribute('r'))
      runArc.setAttribute(
        'stroke-dasharray',
        `${(share * circumference).toFixed(2)} ${circumference.toFixed(2)}`,
      )
    }
    if (cycle)
      cycle.textContent = `${formatRunWalkField('time', r.runSec, false)} / ${formatRunWalkField('time', r.restSec, false)}`
    const set = (key: string, text: string) => {
      const cell = out(key)
      if (cell) cell.textContent = text
    }
    set('even', paceText(r.evenPaceSecKm, imperial))
    set('cost', `${pct(Math.abs(r.runCost))} ${r.runCost >= 0 ? 'faster' : 'slower'}`)
    set('share', pct(share))
    set('cycles', r.cycles.toFixed(1))
    set(
      'rested',
      r.restSec > 0
        ? `${formatRunWalkField('distance', r.restDistanceM, imperial)} ${imperial ? 'mi' : 'km'}`
        : '–',
    )
    if (thresholdSecKm) {
      const ratio = thresholdSecKm / r.runPaceSecKm - 1
      set(
        'threshold',
        `${pct(Math.abs(ratio))} ${ratio > 0 ? 'faster than' : 'slower than'} ${paceText(thresholdSecKm, imperial)}`,
      )
      const vertex = maxRestAtCap(r, thresholdSecKm)
      set(
        'vertex',
        vertex != null
          ? `${formatRunWalkField('time', vertex, false)} per ${formatRunWalkField('time', r.runSec, false)} run`
          : r.evenPaceSecKm <= thresholdSecKm
            ? 'none: even pace is past threshold'
            : '–',
      )
    } else {
      set('threshold', '–')
      set('vertex', '–')
    }
  }

  const solve = () => {
    result = solveRunWalk(unknown, state)
    if (result.ok) state[SOLVED_FIELD[unknown]] = result[SOLVED_FIELD[unknown]]
  }

  const applyModelFinish = () => {
    const model = modelSplit()
    if (unknown !== 'finish' && model > 0) state.finishSec = Math.round(model / 60) * 60
  }

  const select = <T>(
    cell: HTMLElement,
    groups: SelectGroup<T>[],
    selected: T,
    change: (value: T) => void,
  ) => {
    const picker = buildSelect({
      id: `${cell.id}-options`,
      label: cell.previousElementSibling!.textContent,
      groups,
      selected,
      floating: true,
      onSelect: value => {
        change(value)
        solve()
        write()
      },
    })
    cell.replaceChildren(picker.element)
    signal.addEventListener('abort', picker.mount(), { once: true })
    return picker
  }
  const choices = <T extends { label: string }>(items: readonly T[]) =>
    items.map(value => ({ value, label: value.label }))
  const custom = { value: null, label: 'custom' }
  const races = select<RunWalkRace | null>(
    raceCell,
    [
      { label: 'triathlon', options: choices(RUN_WALK_RACES) },
      { label: 'running', options: choices(RUN_WALK_ROAD) },
      { options: [custom] },
    ],
    race,
    selected => {
      race = selected
      if (!race) return
      state.distanceM = race.distanceM
      finishEdited = false
      applyModelFinish()
    },
  )
  const intervals = select<RunWalkPattern | null>(
    intervalCell,
    [{ options: [...choices(RUN_WALK_PATTERNS), custom] }],
    pattern,
    selected => {
      if (!selected) return
      state.runSec = selected.runSec
      state.restSec = selected.restSec
      state.restPaceSecKm = selected.restPaceSecKm
    },
  )
  select(solveCell, [{ options: RUN_WALK_SOLVERS }], unknown, selected => {
    unknown = selected
  })

  panel.addEventListener(
    'input',
    event => {
      const input = event.target
      if (!(input instanceof HTMLInputElement) || input.readOnly) return
      const key = RUN_WALK_FIELDS.find(item => item.key === input.dataset.field)?.key
      if (!key) return
      const value = parseRunWalkField(kind(key), input.value, options.imperial())
      if (Number.isNaN(value)) {
        input.setAttribute('aria-invalid', 'true')
        if (status) status.textContent = `cannot read ${label(key)}`
        return
      }
      input.removeAttribute('aria-invalid')
      state[key] = value
      if (key === 'finishSec') finishEdited = true
      if (key === 'distanceM') {
        race = null
        races.setSelected(null)
      }
      if (key === 'runSec' || key === 'restSec' || key === 'restPaceSecKm')
        intervals.setSelected(null)
      solve()
      write(input)
    },
    { signal },
  )
  // Leaving a field puts back the canonical text, or the last good value after a bad entry.
  panel.addEventListener('change', () => write(), { signal })
  const onUnit = () => write()
  window.addEventListener('tri:unit', onUnit)

  // Replace the flat calibrated estimate with the pace model's run split at each race distance.
  const refine = async () => {
    const pace = options.pace
    if (!pace.forecaster?.ready && !(await pace.loading)) return
    const forecaster = pace.forecaster
    if (!forecaster?.ready || signal.aborted) return
    // The same distance can be a road race or a run off the bike. Only the latter has a penalty.
    for (const { distanceM } of [...RUN_WALK_RACES, ...RUN_WALK_ROAD]) {
      if (forecasts.has(distanceM)) continue
      const distanceKm = distanceM / 1000
      const forecast = await forecaster.forecastLeg({
        sport: 'run',
        distanceKm,
        // The v18 model predicts hilly courses faster than flat ones; the calculator also uses 0.
        elevationM: 0,
        tempC: null,
        windKph: null,
      })
      if (signal.aborted) return
      if (!forecast || !(forecast.mu > 0)) continue
      forecasts.set(distanceM, 1000 / forecast.mu)
      if (race?.distanceM === distanceM) {
        if (!finishEdited) applyModelFinish()
        solve()
        write()
      }
    }
    write()
  }

  write()
  void refine()
  return () => {
    controller.abort()
    window.removeEventListener('tri:unit', onUnit)
  }
}
