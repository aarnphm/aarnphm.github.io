import {
  DEFAULT_TIRE_PRESSURE_SELECTION,
  formatTirePressureWeight,
  isTirePressureBalanceId,
  isTirePressureBikeId,
  isTirePressureBikeMassLb,
  isTirePressureInnerWidthMm,
  isTirePressureMeasuredWidthMm,
  isTirePressureWidthMode,
  isTirePressureRiderKg,
  isTirePressureSetupId,
  isTirePressureSpeed,
  isTirePressureSurfaceId,
  isTirePressureTireId,
  isTirePressureWheelId,
  isTirePressureWeightUnit,
  tirePressureBike,
  tirePressureSetups,
  TIRE_PRESSURE_BIKES,
  TIRE_PRESSURE_BALANCES,
  TIRE_PRESSURE_SPEEDS,
  TIRE_PRESSURE_SURFACES,
  TIRE_PRESSURE_TIRES,
  TIRE_PRESSURE_WHEELS,
  TIRE_PRESSURE_WEIGHT_UNITS,
  updateTirePressureSelection,
  type TirePressureSelection,
} from '../../../../util/triathlon-tire-pressure'
import { readTirePressureSelection } from '../../tools/tire-pressure'

export type TirePressurePaletteStep =
  | 'weightUnit'
  | 'riderMass'
  | 'bike'
  | 'bikeMass'
  | 'balance'
  | 'wheel'
  | 'customWheelFront'
  | 'customWheelRear'
  | 'widthMode'
  | 'measuredTireFront'
  | 'measuredTireRear'
  | 'tire'
  | 'setup'
  | 'surface'
  | 'speed'
  | 'result'

export type TirePressurePaletteInputStep = Exclude<TirePressurePaletteStep, 'result'>

export const nextTirePressurePaletteStep = (
  step: TirePressurePaletteInputStep,
  selection: TirePressureSelection = DEFAULT_TIRE_PRESSURE_SELECTION,
  editEnd: TirePressurePaletteInputStep | null = null,
): TirePressurePaletteStep => {
  if (step === editEnd) return 'result'
  if (step === 'weightUnit') return 'riderMass'
  if (step === 'riderMass') return 'bike'
  if (step === 'bike') return 'bikeMass'
  if (step === 'bikeMass') return 'balance'
  if (step === 'balance') return 'wheel'
  if (step === 'wheel') return selection.wheel === 'custom' ? 'customWheelFront' : 'widthMode'
  if (step === 'customWheelFront') return 'customWheelRear'
  if (step === 'customWheelRear') return 'widthMode'
  if (step === 'widthMode') return 'measuredTireFront'
  if (step === 'measuredTireFront')
    return selection.widthMode === 'separate'
      ? 'measuredTireRear'
      : editEnd === 'measuredTireRear'
        ? 'result'
        : 'tire'
  if (step === 'measuredTireRear') return 'tire'
  if (step === 'tire') return 'setup'
  if (step === 'setup') return 'surface'
  if (step === 'surface') return 'speed'
  return 'result'
}

export const previousTirePressurePaletteStep = (
  step: TirePressurePaletteStep,
  selection: TirePressureSelection = DEFAULT_TIRE_PRESSURE_SELECTION,
  editStart: TirePressurePaletteInputStep | null = null,
): TirePressurePaletteStep | 'commands' => {
  if (step === 'result') return 'commands'
  if (step === editStart) return 'result'
  if (step === 'speed') return 'surface'
  if (step === 'surface') return 'setup'
  if (step === 'setup') return 'tire'
  if (step === 'tire')
    return selection.widthMode === 'separate' ? 'measuredTireRear' : 'measuredTireFront'
  if (step === 'measuredTireRear') return 'measuredTireFront'
  if (step === 'measuredTireFront') return 'widthMode'
  if (step === 'widthMode') return selection.wheel === 'custom' ? 'customWheelRear' : 'wheel'
  if (step === 'customWheelRear') return 'customWheelFront'
  if (step === 'customWheelFront') return 'wheel'
  if (step === 'wheel') return 'balance'
  if (step === 'balance') return 'bikeMass'
  if (step === 'bikeMass') return 'bike'
  if (step === 'bike') return 'riderMass'
  if (step === 'riderMass') return 'weightUnit'
  return 'commands'
}

export const tirePressurePaletteSelectionIndex = (
  step: TirePressurePaletteStep,
  selection: TirePressureSelection,
): number => {
  if (step === 'widthMode') return selection.widthMode === 'shared' ? 0 : 1
  if (step === 'weightUnit')
    return Math.max(0, TIRE_PRESSURE_WEIGHT_UNITS.indexOf(selection.weightUnit))
  if (step === 'bike')
    return Math.max(
      0,
      TIRE_PRESSURE_BIKES.findIndex(bike => bike.id === selection.bike),
    )
  if (step === 'balance')
    return Math.max(
      0,
      TIRE_PRESSURE_BALANCES.findIndex(balance => balance.id === selection.balance),
    )
  if (step === 'wheel')
    return Math.max(
      0,
      TIRE_PRESSURE_WHEELS.findIndex(wheel => wheel.id === selection.wheel),
    )
  if (step === 'tire')
    return Math.max(
      0,
      TIRE_PRESSURE_TIRES.findIndex(tire => tire.id === selection.tire),
    )
  if (step === 'setup')
    return Math.max(
      0,
      tirePressureSetups(selection.tire).findIndex(setup => setup.id === selection.setup),
    )
  if (step === 'surface')
    return Math.max(
      0,
      TIRE_PRESSURE_SURFACES.findIndex(surface => surface.id === selection.surface),
    )
  if (step === 'speed')
    return Math.max(
      0,
      TIRE_PRESSURE_SPEEDS.findIndex(speed => speed.mph === selection.speedMph),
    )
  return 0
}

export const tirePressureSelectionFromRoot = (root: HTMLElement): TirePressureSelection => {
  const calculator = root.querySelector<HTMLElement>('.tri-pressure')
  const rootRiderKg = Number(calculator?.dataset.riderKg)
  const stored = readTirePressureSelection(
    isTirePressureRiderKg(rootRiderKg) ? rootRiderKg : null,
    calculator?.dataset.weightDate,
  )
  const weightUnit = calculator?.dataset.weightUnit
  const bike = calculator?.dataset.bike
  const bikeMassLb = Number(calculator?.dataset.bikeMassLb)
  const balance = calculator?.dataset.balance
  const wheel = calculator?.dataset.wheel
  const customWheelFrontMm = Number(calculator?.dataset.customWheelFrontMm)
  const customWheelRearMm = Number(calculator?.dataset.customWheelRearMm)
  const measuredTireFrontMm = Number(calculator?.dataset.measuredTireFrontMm)
  const measuredTireRearMm = Number(calculator?.dataset.measuredTireRearMm)
  const widthMode = calculator?.dataset.widthMode
  const tire = calculator?.dataset.tire
  const setup = calculator?.dataset.setup
  const surface = calculator?.dataset.surface
  const speedMph = Number(calculator?.dataset.speedMph)
  const selectedBike = bike && isTirePressureBikeId(bike) ? bike : stored.bike
  const selection: TirePressureSelection = {
    riderKg: isTirePressureRiderKg(rootRiderKg) ? rootRiderKg : stored.riderKg,
    weightUnit: weightUnit && isTirePressureWeightUnit(weightUnit) ? weightUnit : stored.weightUnit,
    bike: selectedBike,
    bikeMassesLb: isTirePressureBikeMassLb(bikeMassLb)
      ? { ...stored.bikeMassesLb, [selectedBike]: bikeMassLb }
      : stored.bikeMassesLb,
    balance: balance && isTirePressureBalanceId(balance) ? balance : stored.balance,
    wheel: wheel && isTirePressureWheelId(wheel) ? wheel : stored.wheel,
    widthMode: widthMode && isTirePressureWidthMode(widthMode) ? widthMode : stored.widthMode,
    customWheel: {
      frontInnerWidthMm: isTirePressureInnerWidthMm(customWheelFrontMm)
        ? customWheelFrontMm
        : stored.customWheel.frontInnerWidthMm,
      rearInnerWidthMm: isTirePressureInnerWidthMm(customWheelRearMm)
        ? customWheelRearMm
        : stored.customWheel.rearInnerWidthMm,
    },
    measuredTire: {
      frontWidthMm: isTirePressureMeasuredWidthMm(measuredTireFrontMm)
        ? measuredTireFrontMm
        : stored.measuredTire.frontWidthMm,
      rearWidthMm: isTirePressureMeasuredWidthMm(measuredTireRearMm)
        ? measuredTireRearMm
        : stored.measuredTire.rearWidthMm,
    },
    tire: tire && isTirePressureTireId(tire) ? tire : stored.tire,
    setup: setup && isTirePressureSetupId(setup) ? setup : stored.setup,
    surface: surface && isTirePressureSurfaceId(surface) ? surface : stored.surface,
    speedMph: isTirePressureSpeed(speedMph) ? speedMph : stored.speedMph,
  }
  return updateTirePressureSelection(selection, { field: 'tire', value: selection.tire })
}

export type PaletteMode = 'commands' | TirePressurePaletteStep

export function configurePressureInput(
  input: HTMLInputElement,
  mode: PaletteMode,
  pressureSelection: TirePressureSelection,
) {
  const editable =
    mode === 'riderMass' ||
    mode === 'bikeMass' ||
    mode === 'customWheelFront' ||
    mode === 'customWheelRear' ||
    mode === 'measuredTireFront' ||
    mode === 'measuredTireRear'
  input.readOnly = mode !== 'commands' && !editable
  input.inputMode = editable ? 'decimal' : 'search'
  input.value =
    mode === 'commands'
      ? ''
      : mode === 'riderMass'
        ? pressureSelection.riderKg == null
          ? ''
          : formatTirePressureWeight(pressureSelection.riderKg, pressureSelection.weightUnit)
        : mode === 'bikeMass'
          ? String(pressureSelection.bikeMassesLb[pressureSelection.bike])
          : mode === 'customWheelFront'
            ? String(pressureSelection.customWheel.frontInnerWidthMm)
            : mode === 'customWheelRear'
              ? String(pressureSelection.customWheel.rearInnerWidthMm)
              : mode === 'measuredTireFront'
                ? String(pressureSelection.measuredTire.frontWidthMm)
                : mode === 'measuredTireRear'
                  ? String(pressureSelection.measuredTire.rearWidthMm)
                  : `tire pressure / ${mode}`
  input.setAttribute(
    'aria-label',
    mode === 'commands'
      ? 'command'
      : mode === 'riderMass'
        ? `rider weight in ${pressureSelection.weightUnit}`
        : mode === 'bikeMass'
          ? `${tirePressureBike(pressureSelection.bike).label} weight in pounds`
          : mode === 'customWheelFront'
            ? 'front internal rim width in millimetres'
            : mode === 'customWheelRear'
              ? 'rear internal rim width in millimetres'
              : mode === 'measuredTireFront'
                ? `${pressureSelection.widthMode === 'shared' ? 'shared' : 'front'} measured tire width in millimetres`
                : mode === 'measuredTireRear'
                  ? 'rear measured tire width in millimetres'
                  : `tire pressure ${mode}`,
  )
  return editable
}
