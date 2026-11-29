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
import { RUN_WALK_FIELDS } from '../../pages/triathlon-panels/run-walk'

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
  const races = Array.from(panel.querySelectorAll<HTMLButtonElement>('button[data-race]'))
  const patterns = Array.from(panel.querySelectorAll<HTMLButtonElement>('button[data-run]'))
  const solves = Array.from(panel.querySelectorAll<HTMLButtonElement>('button[data-solve]'))
  const runArc = panel.querySelector<SVGCircleElement>('.tri-rw-run')
  const cycle = panel.querySelector<HTMLElement>('.tri-rw-cycle')
  const status = panel.querySelector<HTMLElement>('.tri-rw-status')
  const out = (key: string) => panel.querySelector<HTMLElement>(`[data-out="${key}"]`)
  const thresholdSecKm = Number(panel.dataset.threshold) || null

  let unknown = (panel.dataset.unknown as RunWalkUnknown | undefined) ?? 'run'
  let race: HTMLButtonElement | null =
    races.find(button => button.getAttribute('aria-pressed') === 'true') ?? races[0] ?? null
  let finishEdited = false
  const pattern = patterns.find(button => button.getAttribute('aria-pressed') === 'true')
  // Exact values from the buttons; the server's field text is rounded to imperial units.
  const state: RunWalkInput = {
    distanceM: Number(race?.dataset.distance),
    finishSec: parseRunWalkField('time', inputs.get('finishSec')?.value ?? '', true),
    runSec: Number(pattern?.dataset.run),
    restSec: Number(pattern?.dataset.rest),
    runPaceSecKm: Number(panel.dataset.pace),
    restPaceSecKm: Number(pattern?.dataset.restPace),
  }
  let result: RunWalkResult = solveRunWalk(unknown, state)

  const press = (group: HTMLButtonElement[], on: HTMLButtonElement | null) => {
    for (const button of group) button.setAttribute('aria-pressed', String(button === on))
  }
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
    for (const button of solves)
      button.setAttribute('aria-pressed', String(button.dataset.solve === unknown))
    const model = Number(race?.dataset.model)
    const modelOut = out('model')
    if (modelOut)
      modelOut.textContent = race && model > 0 ? formatRunWalkField('time', model, true) : '–'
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
    const model = Number(race?.dataset.model)
    if (unknown !== 'finish' && model > 0) state.finishSec = Math.round(model / 60) * 60
  }

  panel.addEventListener(
    'input',
    event => {
      const input = event.target
      if (!(input instanceof HTMLInputElement) || input.readOnly) return
      const key = input.dataset.field as keyof RunWalkInput | undefined
      if (!key || !inputs.has(key)) return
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
        press(races, null)
      }
      if (key === 'runSec' || key === 'restSec' || key === 'restPaceSecKm') press(patterns, null)
      solve()
      write(input)
    },
    { signal },
  )
  // Leaving a field puts back the canonical text, or the last good value after a bad entry.
  panel.addEventListener('change', () => write(), { signal })
  panel.addEventListener(
    'click',
    event => {
      const button = (event.target as Element | null)?.closest<HTMLButtonElement>('button')
      if (!button || !panel.contains(button)) return
      if (button.dataset.race) {
        race = button
        press(races, button)
        state.distanceM = Number(button.dataset.distance)
        finishEdited = false
        applyModelFinish()
      } else if (button.dataset.run) {
        press(patterns, button)
        state.runSec = Number(button.dataset.run)
        state.restSec = Number(button.dataset.rest)
        state.restPaceSecKm = Number(button.dataset.restPace)
      } else if (button.dataset.solve) {
        unknown = button.dataset.solve as RunWalkUnknown
      } else return
      solve()
      write()
    },
    { signal },
  )
  const onUnit = () => write()
  window.addEventListener('tri:unit', onUnit)

  // Replace the flat calibrated estimate with the pace model's run split at each race distance.
  const refine = async () => {
    const pace = options.pace
    if (!pace.forecaster?.ready && !(await pace.loading)) return
    const forecaster = pace.forecaster
    if (!forecaster?.ready || signal.aborted) return
    for (const button of races) {
      const distanceKm = Number(button.dataset.distance) / 1000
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
      const sec = ((distanceKm * 1000) / forecast.mu) * (1 + Number(button.dataset.penalty) / 100)
      button.dataset.model = String(sec)
      button.dataset.modelSource = 'pace-model'
      if (button === race) {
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
