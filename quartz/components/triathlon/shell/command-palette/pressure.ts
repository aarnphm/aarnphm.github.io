import type { TriathlonContext } from '../../runtime/context'
import type { Cmd } from './commands'
import { triText } from '../../../../util/triathlon-i18n'
import {
  calculateTirePressure,
  formatTirePressurePsi,
  formatTirePressureWeight,
  isTirePressureBikeMassLb,
  isTirePressureInnerWidthMm,
  isTirePressureMeasuredWidthMm,
  isTirePressureRiderKg,
  latestMorningBodyWeight,
  selectedTirePressureWheel,
  tirePressureBalance,
  tirePressureBike,
  tirePressureSetup,
  tirePressureSetups,
  tirePressureSurface,
  tirePressureTire,
  tirePressureWeightToKg,
  TIRE_PRESSURE_BIKES,
  TIRE_PRESSURE_BALANCES,
  TRI_TIRE_PRESSURE_CHANGE_EVENT,
  TRI_TIRE_PRESSURE_OPEN_EVENT,
  TIRE_PRESSURE_SPEEDS,
  TIRE_PRESSURE_SURFACES,
  TIRE_PRESSURE_TIRES,
  TIRE_PRESSURE_WHEELS,
  TIRE_PRESSURE_WEIGHT_UNITS,
  updateTirePressureSelection,
  type TirePressureChange,
  type TirePressureWidthMode,
} from '../../../../util/triathlon-tire-pressure'
import { storeTirePressureSelection } from '../../tools/tire-pressure'
import {
  configurePressureInput,
  nextTirePressurePaletteStep,
  previousTirePressurePaletteStep,
  tirePressurePaletteSelectionIndex,
  tirePressureSelectionFromRoot,
  type PaletteMode,
  type TirePressurePaletteInputStep,
} from './pressure-steps'

interface PaletteActions {
  close: () => void
  navTo: (path: string) => void
  showStep: (index: number) => void
  refresh: () => void
}

export function createPressurePalette(
  root: HTMLElement,
  context: TriathlonContext,
  input: HTMLInputElement,
  { close, navTo, showStep, refresh }: PaletteActions,
) {
  let mode: PaletteMode = 'commands'
  let pressureEditStart: TirePressurePaletteInputStep | null = null
  let pressureEditEnd: TirePressurePaletteInputStep | null = null
  let pressureSelection = tirePressureSelectionFromRoot(root)
  const pressureWeightDate = root.querySelector<HTMLElement>('.tri-pressure')?.dataset.weightDate

  const updatePressureSelection = (change: TirePressureChange): void => {
    pressureSelection = updateTirePressureSelection(pressureSelection, change)
    storeTirePressureSelection(pressureSelection, pressureWeightDate)
    root.dispatchEvent(new CustomEvent(TRI_TIRE_PRESSURE_CHANGE_EVENT, { detail: change }))
  }

  const pressureRecommendation = () => calculateTirePressure(pressureSelection)

  const tirePressureHint = (): string => {
    const recommendation = pressureRecommendation()
    return recommendation
      ? `${formatTirePressurePsi(recommendation.frontPsi)}/${formatTirePressurePsi(recommendation.rearPsi)} PSI`
      : 'daily PSI'
  }

  const selectPressure = (change: TirePressureChange): void => {
    if (mode === 'commands' || mode === 'result') return
    const step = mode
    updatePressureSelection(change)
    setPressureMode(nextTirePressurePaletteStep(step, pressureSelection, pressureEditEnd))
  }

  const pressureCommands = (): Cmd[] | null => {
    if (mode === 'weightUnit')
      return TIRE_PRESSURE_WEIGHT_UNITS.map(unit => ({
        label: () => `${unit === pressureSelection.weightUnit ? '✓ ' : ''}${unit}`,
        hint: unit === 'kg' ? 'kilograms' : 'pounds',
        keys: `${unit} kilograms pounds lbs rider weight mass`,
        run: () => selectPressure({ field: 'weightUnit', value: unit }),
      }))
    if (mode === 'riderMass') {
      const value = Number(input.value)
      const riderKg = tirePressureWeightToKg(value, pressureSelection.weightUnit)
      const valid = isTirePressureRiderKg(riderKg)
      return [
        {
          label: () =>
            valid
              ? `rider weight · ${input.value} ${pressureSelection.weightUnit}`
              : `enter ${pressureSelection.weightUnit === 'kg' ? '25–200 kg' : '55.1–440.9 lb'}`,
          hint: valid ? 'use current weight' : 'valid weight required',
          keys: 'rider body weight mass kilograms kg pounds lb custom',
          run: () => {
            if (valid) selectPressure({ field: 'riderMass', valueKg: riderKg })
          },
        },
      ]
    }
    if (mode === 'bike')
      return TIRE_PRESSURE_BIKES.map(bike => ({
        label: () => `${bike.id === pressureSelection.bike ? '✓ ' : ''}${bike.label}`,
        hint: () => `${pressureSelection.bikeMassesLb[bike.id]} lb equipped`,
        keys: `${bike.id} ${bike.label} custom weight mass pounds lb`,
        run: () => selectPressure({ field: 'bike', value: bike.id }),
      }))
    if (mode === 'bikeMass') {
      const bike = tirePressureBike(pressureSelection.bike)
      const mass = Number(input.value)
      const valid = isTirePressureBikeMassLb(mass)
      return [
        {
          label: () => (valid ? `${bike.label} · ${mass} lb` : `${bike.label} · enter 10–80 lb`),
          hint: valid ? 'use custom weight' : 'custom value required',
          keys: `${bike.label} weight mass pounds lb custom`,
          run: () => {
            if (valid) selectPressure({ field: 'bikeMass', bike: bike.id, value: mass })
          },
        },
      ]
    }
    if (mode === 'balance')
      return TIRE_PRESSURE_BALANCES.map(balance => ({
        label: () => `${balance.id === pressureSelection.balance ? '✓ ' : ''}${balance.label}`,
        hint: `${balance.frontPercent}% front · ${balance.rearPercent}% rear`,
        keys: `${balance.id} ${balance.label} balance distribution front rear`,
        run: () => selectPressure({ field: 'balance', value: balance.id }),
      }))
    if (mode === 'wheel')
      return TIRE_PRESSURE_WHEELS.map(wheel => ({
        label: () => `${wheel.id === pressureSelection.wheel ? '✓ ' : ''}${wheel.label}`,
        hint: (() => {
          const selectedWheel =
            wheel.id === 'custom' ? { ...wheel, ...pressureSelection.customWheel } : wheel
          return selectedWheel.frontInnerWidthMm === selectedWheel.rearInnerWidthMm
            ? `${selectedWheel.frontInnerWidthMm} mm internal`
            : `${selectedWheel.frontInnerWidthMm}/${selectedWheel.rearInnerWidthMm} mm internal`
        })(),
        keys: `${wheel.id} ${wheel.label}`,
        run: () => selectPressure({ field: 'wheel', value: wheel.id }),
      }))
    if (mode === 'customWheelFront' || mode === 'customWheelRear') {
      const axle = mode === 'customWheelFront' ? 'front' : 'rear'
      const width = Number(input.value)
      const valid = isTirePressureInnerWidthMm(width)
      return [
        {
          label: () =>
            valid ? `${axle} internal width · ${width} mm` : `${axle} width · enter 13–35 mm`,
          hint: valid ? 'use measured width' : 'valid width required',
          keys: `${axle} wheel rim internal width millimetres mm custom`,
          run: () => {
            if (valid) selectPressure({ field: 'customWheelWidth', axle, value: width })
          },
        },
      ]
    }
    if (mode === 'widthMode') {
      const modes: readonly TirePressureWidthMode[] = ['shared', 'separate']
      return modes.map(value => ({
        label: () =>
          `${value === pressureSelection.widthMode ? '✓ ' : ''}${triText(context.presentation.locale, value === 'shared' ? 'both tires' : 'customized front/rear width')}`,
        hint: value === 'shared' ? 'one measured width' : 'front / rear',
        keys: `${value} advanced measured tire casing width front rear same both`,
        run: () => selectPressure({ field: 'widthMode', value }),
      }))
    }
    if (mode === 'measuredTireFront' || mode === 'measuredTireRear') {
      const axle = mode === 'measuredTireFront' ? 'front' : 'rear'
      const label = pressureSelection.widthMode === 'shared' ? 'shared' : axle
      const width = Number(input.value)
      const valid = isTirePressureMeasuredWidthMm(width)
      return [
        {
          label: () =>
            valid
              ? `${label} measured tire width · ${width} mm`
              : `${label} measured tire width · enter 20–65 mm`,
          hint: valid ? 'use measured width' : 'whole millimetres required',
          keys: `${axle} measured tire casing width millimetres mm`,
          run: () => {
            if (valid) selectPressure({ field: 'measuredTireWidth', axle, value: width })
          },
        },
      ]
    }
    if (mode === 'tire')
      return TIRE_PRESSURE_TIRES.map(tire => ({
        label: () =>
          `${tire.id === pressureSelection.tire ? '✓ ' : ''}${triText(context.presentation.locale, tire.label)}`,
        hint: triText(context.presentation.locale, tire.detail),
        keys: `${tire.id} ${tire.label} ${tire.detail}`,
        run: () => selectPressure({ field: 'tire', value: tire.id }),
      }))
    if (mode === 'setup')
      return tirePressureSetups(pressureSelection.tire).map(setup => ({
        label: () =>
          `${setup.id === pressureSelection.setup ? '✓ ' : ''}${triText(context.presentation.locale, setup.label)}`,
        hint: triText(context.presentation.locale, setup.detail),
        keys: `${setup.id} ${setup.label} ${setup.detail}`,
        run: () => selectPressure({ field: 'setup', value: setup.id }),
      }))
    if (mode === 'surface')
      return TIRE_PRESSURE_SURFACES.map(surface => ({
        label: () => `${surface.id === pressureSelection.surface ? '✓ ' : ''}${surface.label}`,
        hint: 'dry',
        keys: `${surface.id} ${surface.label}`,
        run: () => selectPressure({ field: 'surface', value: surface.id }),
      }))
    if (mode === 'speed')
      return TIRE_PRESSURE_SPEEDS.map(speed => ({
        label: () => `${speed.mph === pressureSelection.speedMph ? '✓ ' : ''}${speed.label}`,
        hint: `${speed.mph} mph average`,
        keys: `${speed.label} ${speed.mph} mph`,
        run: () => selectPressure({ field: 'speed', value: speed.mph }),
      }))
    if (mode === 'result') {
      const recommendation = pressureRecommendation()
      const bike = tirePressureBike(pressureSelection.bike)
      const balance = tirePressureBalance(pressureSelection.balance)
      const wheel = selectedTirePressureWheel(pressureSelection)
      const tire = tirePressureTire(pressureSelection.tire)
      const setup = tirePressureSetup(pressureSelection.setup)
      const surface = tirePressureSurface(pressureSelection.surface)
      return [
        {
          label: () =>
            recommendation
              ? `front ${formatTirePressurePsi(recommendation.frontPsi)} PSI · rear ${formatTirePressurePsi(recommendation.rearPsi)} PSI`
              : 'morning weight unavailable',
          hint: recommendation
            ? `${formatTirePressureWeight(recommendation.systemKg, pressureSelection.weightUnit)} ${pressureSelection.weightUnit} · open calculator`
            : 'open calculator',
          keys: 'result pressure front rear open',
          run: () => {
            if (root.querySelector('.tri-pressure')) {
              close()
              root.dispatchEvent(new CustomEvent(TRI_TIRE_PRESSURE_OPEN_EVENT))
            } else navTo('/triathlon/calc#tire-pressure')
          },
        },
        {
          label: () =>
            pressureSelection.riderKg == null
              ? 'rider weight · unavailable'
              : `rider weight · ${formatTirePressureWeight(pressureSelection.riderKg, pressureSelection.weightUnit)} ${pressureSelection.weightUnit}`,
          hint: 'change',
          keys: 'rider body weight mass kilograms kg pounds lb change',
          run: () => startPressureEdit('riderMass'),
        },
        {
          label: () => `weight unit · ${pressureSelection.weightUnit}`,
          hint: 'change',
          keys: 'weight unit kilograms kg pounds lb change',
          run: () => startPressureEdit('weightUnit'),
        },
        {
          label: () => `bike · ${bike.label}`,
          hint: 'change',
          keys: 'bike change',
          run: () => startPressureEdit('bike'),
        },
        {
          label: () => `bike weight · ${pressureSelection.bikeMassesLb[bike.id]} lb`,
          hint: 'change',
          keys: 'bike weight mass pounds lb custom change',
          run: () => startPressureEdit('bikeMass'),
        },
        {
          label: () => `balance · ${balance.label}`,
          hint: `${balance.frontPercent}% front · ${balance.rearPercent}% rear`,
          keys: 'balance distribution front rear change',
          run: () => startPressureEdit('balance'),
        },
        {
          label: () => `wheel · ${wheel.label}`,
          hint: 'change',
          keys: 'wheel change',
          run: () => startPressureEdit('wheel'),
        },
        ...(wheel.id === 'custom'
          ? [
              {
                label: () =>
                  `internal width · ${wheel.frontInnerWidthMm}/${wheel.rearInnerWidthMm} mm`,
                hint: 'front / rear',
                keys: 'custom wheel rim internal width front rear change',
                run: () => startPressureEdit('customWheelFront', 'customWheelRear'),
              },
            ]
          : []),
        {
          label: () =>
            pressureSelection.widthMode === 'shared'
              ? `measured tire width · ${pressureSelection.measuredTire.frontWidthMm} mm`
              : `measured tire width · ${pressureSelection.measuredTire.frontWidthMm}/${pressureSelection.measuredTire.rearWidthMm} mm`,
          hint: pressureSelection.widthMode === 'shared' ? 'both tires' : 'front / rear',
          keys: 'advanced shared separate measured tire casing width front rear millimetres mm change',
          run: () => startPressureEdit('widthMode', 'measuredTireRear'),
        },
        {
          label: () =>
            `${triText(context.presentation.locale, 'tire')} · ${triText(context.presentation.locale, tire.label)}`,
          hint: triText(context.presentation.locale, tire.detail),
          keys: `tire model ${tire.label} change`,
          run: () => startPressureEdit('tire'),
        },
        {
          label: () =>
            `${triText(context.presentation.locale, 'tire setup')} · ${triText(context.presentation.locale, setup.label)}`,
          hint: triText(context.presentation.locale, setup.detail),
          keys: 'tire setup tubeless tpu inner tube mounting change',
          run: () => startPressureEdit('setup'),
        },
        {
          label: () => `surface · ${surface.label}`,
          hint: 'change',
          keys: 'surface change',
          run: () => startPressureEdit('surface'),
        },
        {
          label: () => `speed · ${pressureSelection.speedMph} mph`,
          hint: 'change',
          keys: 'speed change',
          run: () => startPressureEdit('speed'),
        },
      ]
    }
    return null
  }

  function startPressureFlow(): void {
    pressureEditStart = null
    pressureEditEnd = null
    setPressureMode('weightUnit')
  }

  function startPressureEdit(
    start: TirePressurePaletteInputStep,
    end: TirePressurePaletteInputStep = start,
  ): void {
    pressureEditStart = start
    pressureEditEnd = end
    setPressureMode(start)
  }

  function setPressureMode(next: PaletteMode): void {
    if (next === 'commands' || next === 'result') {
      pressureEditStart = null
      pressureEditEnd = null
    }
    mode = next
    const editable = configurePressureInput(input, mode, pressureSelection)
    showStep(mode === 'commands' ? 0 : tirePressurePaletteSelectionIndex(mode, pressureSelection))
    if (editable) input.select()
  }

  const analyticsPath = root.dataset.analyticsPath
  if (pressureSelection.riderKg == null && analyticsPath)
    void context.resources.analytics.load(analyticsPath).then(result => {
      if (result.status !== 'ready') return
      const weight = latestMorningBodyWeight(result.value.body.composition)
      if (!weight) return
      pressureSelection = { ...pressureSelection, riderKg: weight.kg }
      refresh()
    })

  return {
    command: {
      label: () => 'tire pressure',
      hint: tirePressureHint,
      keys: 'tire tyre pressure psi front rear pirelli silca cervelo speedmax canyon aeroad cfr hunt aerodynamicist reserve custom wheel bike rider weight kg lb tubeless tpu tube',
      run: startPressureFlow,
    },
    commands: pressureCommands,
    reset() {
      mode = 'commands'
      pressureSelection = tirePressureSelectionFromRoot(root)
      configurePressureInput(input, mode, pressureSelection)
    },
    back(key: string): boolean {
      if (mode === 'commands') return false
      const back = input.readOnly
        ? key === 'ArrowLeft' || key === 'Backspace'
        : key === 'Backspace' && input.value === ''
      if (!back) return false
      setPressureMode(previousTirePressurePaletteStep(mode, pressureSelection, pressureEditStart))
      return true
    },
  }
}
