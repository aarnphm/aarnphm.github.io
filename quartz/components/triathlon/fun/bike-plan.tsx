import { render } from 'preact'
import type { BikeCourse } from '../../pages/triathlon-panels/bike-plan'
import { solveCyclingPlan } from '../../../util/cycling-power-plan'
import { parseRunWalkField } from '../../../util/run-walk-solver'
import { formatDurationClock } from '../../../util/triathlon-calculator'
import {
  tirePressureWeightFromKg,
  tirePressureWeightToKg,
} from '../../../util/triathlon-tire-pressure'
import { highParkUnits } from '../../pages/triathlon-panels/high-park-laps/fields'
import { BikeProfile } from './bike-profile'
import { solverSelect } from './solver-select'

const splitSeconds = (value: string) =>
  /^\d+(?::[0-5]?\d){1,2}$/.test(value.trim()) ? parseRunWalkField('time', value, false) : NaN

export const setupBikePlan = (root: HTMLElement, imperial: () => boolean) => {
  const panel = root.querySelector<HTMLElement>('.tri-bike-plan[data-courses]')
  if (!panel) return null
  const courseCell = panel.querySelector<HTMLElement>('#tri-bike-course')
  const solveCell = panel.querySelector<HTMLElement>('#tri-bike-solve')
  const output = panel.querySelector<HTMLElement>('.tri-bike-output')
  const status = panel.querySelector<HTMLElement>('[role="status"]')
  if (!courseCell || !solveCell || !output || !status) return null
  const courses: BikeCourse[] = JSON.parse(panel.dataset.courses ?? '[]')
  if (!courses.length) return null

  const field = (key: string) =>
    panel.querySelector<HTMLInputElement>(`[data-bike-field="${key}"]`)!
  const watts = field('watts')
  const time = field('timeS')
  const hills = field('hillPct')
  const mass = field('massKg')
  const massLabel = mass.closest('label')?.querySelector('span')
  const massUnit = () => (imperial() ? 'lb' : 'kg')
  const wind = field('headwindKph')
  const windUnit = panel.querySelector<HTMLElement>('#bike-headwindKph-unit')!
  const density = field('airDensity')
  const efficiency = field('efficiencyPct')
  const grade = field('fullGradePct')
  const stop = field('stopSeconds')
  const assumptions = [wind, density, efficiency, grade, stop]
  const wheelNote = panel.querySelector<HTMLElement>('#bike-efficiencyPct-note')!
  const hillNote = panel.querySelector<HTMLElement>('#bike-fullGradePct-note')!
  const stopNote = panel.querySelector<HTMLElement>('#bike-stopSeconds-note')!
  const custom = panel.querySelector<HTMLElement>('[data-bike-custom]')!
  const reset = panel.querySelector<HTMLButtonElement>('[data-bike-reset]')!
  // Unit changes round the display. Only an explicit edit changes the model.
  let massKg = Number(panel.dataset.massKg)
  let headwindKph = Number(wind.defaultValue)
  const drag = field('cda')
  const rolling = field('crr')
  const ftp = Number(panel.dataset.ftp) || null
  let course = courses[0]
  let solveTime = true
  let customTarget = false

  const update = () => {
    custom.hidden = assumptions.every(
      input => input.value.trim() && Number(input.value) === Number(input.defaultValue),
    )
    const target = solveTime ? watts : time
    const solved = solveTime ? time : watts
    for (const input of [watts, time]) {
      input.readOnly = input === solved
      input.toggleAttribute('data-solved', input.readOnly)
      input.removeAttribute('aria-invalid')
    }

    let error = ''
    function read(
      input: HTMLInputElement,
      min: number,
      max: number,
      message: string,
      value = input === time ? splitSeconds(input.value) : Number(input.value),
    ) {
      if (!input.value.trim() || !Number.isFinite(value) || value < min || value > max) {
        input.setAttribute('aria-invalid', 'true')
        error ||= message
      } else input.removeAttribute('aria-invalid')
      return value
    }
    const request = solveTime
      ? { watts: read(target, 1, 2000, 'enter average power from 1 to 2000 W') }
      : { timeS: read(target, 1, 604800, 'enter the bike split as h:mm:ss or mm:ss') }
    const settings = {
      hillPct: read(hills, 0, 30, 'enter a hill adjustment from 0 to 30%'),
      massKg: read(mass, 1, 500, `enter the combined rider and bike mass in ${massUnit()}`, massKg),
      cda: read(drag, 0.01, 2, 'enter a drag area from 0.01 to 2 m²'),
      crr: read(rolling, 0, 0.15, 'enter rolling resistance from 0 to 0.15'),
      headwindKph: read(wind, -Infinity, Infinity, 'enter a wind speed', headwindKph),
      airDensity: read(density, Number.MIN_VALUE, Infinity, 'enter an air density above 0 kg/m³'),
      efficiencyPct: read(
        efficiency,
        Number.MIN_VALUE,
        100,
        'drivetrain efficiency must be above 0% and at most 100%',
      ),
      fullGradePct: read(grade, Number.MIN_VALUE, Infinity, 'enter a grade above 0%'),
      stopSeconds: read(stop, 0, Infinity, 'enter 0 or more seconds per checkpoint'),
    }
    const plan = !error && solveCyclingPlan(course, { ...request, ...settings })
    wheelNote.textContent = plan
      ? `${Math.round(plan.watts)} W at the pedals → ${Math.round((plan.watts * settings.efficiencyPct) / 100)} W at the wheel`
      : 'share of pedal power that reaches the wheel'
    if (hills.hasAttribute('aria-invalid') || grade.hasAttribute('aria-invalid'))
      hillNote.textContent = 'grade where the hill adjustment reaches its limit'
    else if (!settings.hillPct) hillNote.textContent = 'steady power at every grade'
    else
      hillNote.textContent = `+${settings.hillPct}% uphill, −${settings.hillPct}% downhill. half the grade, half the change.`
    if (!plan) stopNote.textContent = 'one stop per checkpoint before the finish'
    else if (!plan.stopSeconds)
      stopNote.textContent = `${plan.splits.length - 1} checkpoints before the finish. stops count toward elapsed time.`
    else
      stopNote.textContent = `${plan.splits.length - 1} × ${plan.stopSeconds} s = ${formatDurationClock(plan.timeS - plan.movingTimeS)} stopped. average power excludes stops.`
    if (!plan) {
      status.textContent = error || 'no solution for this split between 1 and 2000 W'
      solved.value = ''
      render(null, output)
      return
    }
    status.textContent = ''
    solved.value = solveTime
      ? formatDurationClock(plan.timeS)
      : String(Math.round(plan.watts * 10) / 10)
    render(
      <BikeProfile
        key={course.label}
        course={course}
        plan={plan}
        ftp={ftp}
        imperial={imperial()}
      />,
      output,
    )
  }

  const controller = new AbortController()
  const { signal } = controller
  const select = solverSelect(signal, update)
  select(
    courseCell,
    [{ options: courses.map(value => ({ label: value.label, value })) }],
    course,
    chosen => {
      course = chosen
      if (solveTime && !customTarget && ftp)
        watts.value = String(Math.round(ftp * course.intensity))
    },
  )
  select(
    solveCell,
    [
      {
        options: [
          { label: 'bike split', value: true },
          { label: 'average power', value: false },
        ],
      },
    ],
    solveTime,
    chosen => {
      solveTime = chosen
    },
  )

  panel.addEventListener(
    'input',
    event => {
      const input = event.target
      if (!(input instanceof HTMLInputElement) || !input.dataset.bikeField || input.readOnly) return
      if (input === mass)
        massKg = mass.value.trim() ? tirePressureWeightToKg(Number(mass.value), massUnit()) : NaN
      if (input === wind)
        headwindKph = wind.value.trim()
          ? Number(wind.value) / highParkUnits(imperial()).kmh(1)
          : NaN
      if (input === time || input === watts) customTarget = true
      update()
    },
    { signal },
  )
  reset.addEventListener(
    'click',
    () => {
      for (const input of assumptions) input.value = input.defaultValue
      headwindKph = Number(wind.defaultValue)
      update()
    },
    { signal },
  )
  const syncUnits = () => {
    const speed = highParkUnits(imperial())
    windUnit.textContent = speed.speed
    if (Number.isFinite(headwindKph)) wind.value = String(Number(speed.kmh(headwindKph).toFixed(2)))
    const unit = massUnit()
    if (massLabel) massLabel.textContent = `total ${unit}`
    if (Number.isFinite(massKg)) mass.value = tirePressureWeightFromKg(massKg, unit).toFixed(1)
    update()
  }
  window.addEventListener('tri:unit', syncUnits, { signal })
  syncUnits()
  return () => {
    controller.abort()
    render(null, output)
  }
}
