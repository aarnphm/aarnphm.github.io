import type { ActivityKind, StravaActivityDetail } from '../../../../plugins/stores/strava'
import type { TriathlonPresentation } from '../../../../util/triathlon-presentation'
import { parseElapsedPauses } from '../../../../util/elapsed-axis'
import {
  type ActivityAnalysisChartDomain,
  type ActivitySelectionSummary,
  type activityRouteDrawing,
  activityCadenceScale,
  activityCadenceUnit,
  activitySelectionSummary,
  analysisChartSelectionBounds,
  analysisHeartRateChangeText,
  clock,
  formatAltitude,
  formatRespirationRate,
  formatTemperature,
  KM_TO_MI,
  scrubDist,
  speedKph,
} from '../../../../util/triathlon-card'
import { triText } from '../../../../util/triathlon-i18n'
import { isRecord } from '../../../../util/type-guards'
import { setText } from '../../runtime/dom'
import { mountWorkoutLapHover } from '../workout-lap-hover'

export type ActivityAnalysisRange = ActivitySelectionSummary & {
  averageGradePct?: number | null
  heartRateChange?: StravaActivityDetail['analysisRanges'][number]['heartRateChange']
  button: HTMLButtonElement | null
  kind: 'lap' | 'segment' | 'climb' | null
  id: string | null
  label: string
}

type PresetActivityAnalysisRange = ActivityAnalysisRange & {
  button: HTMLButtonElement
  kind: 'lap' | 'segment' | 'climb'
  id: string
}

export const analysisFinite = (value: string | undefined): number | null => {
  if (value == null || value === '') return null
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : null
}

export const analysisDomainFromChart = (svg: SVGSVGElement): ActivityAnalysisChartDomain | null => {
  const startElapsedS = analysisFinite(svg.dataset.domainStartElapsedS)
  const endElapsedS = analysisFinite(svg.dataset.domainEndElapsedS)
  if (startElapsedS != null && endElapsedS != null)
    return { startElapsedS, endElapsedS, pauses: parseElapsedPauses(svg.dataset.domainPauses) }
  const startDistanceKm = analysisFinite(svg.dataset.domainStartDistanceKm)
  const endDistanceKm = analysisFinite(svg.dataset.domainEndDistanceKm)
  return startDistanceKm != null && endDistanceKm != null
    ? { startDistanceKm, endDistanceKm }
    : null
}

export const analysisRouteIndex = (
  route: StravaActivityDetail['route'],
  targetDistanceKm: number,
): number => {
  let low = 0
  let high = route.length
  while (low < high) {
    const middle = low + Math.floor((high - low) / 2)
    if (route[middle].d < targetDistanceKm) low = middle + 1
    else high = middle
  }
  if (low === 0) return 0
  if (low >= route.length) return route.length - 1
  return targetDistanceKm - route[low - 1].d <= route[low].d - targetDistanceKm ? low - 1 : low
}

export const analysisRate = (
  presentation: TriathlonPresentation,
  sport: ActivityKind,
  valueKph: number,
): string => {
  if (valueKph <= 0) return '—'
  if (sport === 'bike') return speedKph(presentation, valueKph)
  if (sport === 'swim') return `${clock(360 / valueKph)} /100m`
  const imperial = presentation.distance === 'imperial'
  const distanceScale = imperial ? KM_TO_MI : 1
  return `${clock(3600 / (valueKph * distanceScale))} /${imperial ? 'mi' : 'km'}`
}

const analysisRangeFromButton = (button: HTMLButtonElement): PresetActivityAnalysisRange | null => {
  const kind = button.dataset.rangeKind
  const id = button.dataset.rangeId
  const startElapsedS = analysisFinite(button.dataset.startElapsedS)
  const endElapsedS = analysisFinite(button.dataset.endElapsedS)
  const startDistanceKm = analysisFinite(button.dataset.startDistanceKm)
  const endDistanceKm = analysisFinite(button.dataset.endDistanceKm)
  if (
    (kind !== 'lap' && kind !== 'segment' && kind !== 'climb') ||
    id == null ||
    startElapsedS == null ||
    endElapsedS == null ||
    startDistanceKm == null ||
    endDistanceKm == null
  )
    return null
  const startBpm = analysisFinite(button.dataset.startHeartRate)
  const endBpm = analysisFinite(button.dataset.endHeartRate)
  return {
    button,
    kind,
    id,
    startElapsedS,
    endElapsedS,
    label:
      button.dataset.rangeLabel ??
      button.querySelector<HTMLElement>('.tri-analysis-range-title')?.textContent?.trim() ??
      button.textContent?.trim() ??
      id,
    startDistanceKm,
    endDistanceKm,
    distanceKm: analysisFinite(button.dataset.distanceKm) ?? endDistanceKm - startDistanceKm,
    durationS: analysisFinite(button.dataset.durationS) ?? 0,
    elevationGainM: analysisFinite(button.dataset.elevationGainM),
    averageGradePct: analysisFinite(button.dataset.averageGradePct),
    averageSpeedKph: analysisFinite(button.dataset.averageSpeedKph),
    averageHeartRate: analysisFinite(button.dataset.averageHeartRate),
    averageWatts: analysisFinite(button.dataset.averageWatts),
    averageCadence: analysisFinite(button.dataset.averageCadence),
    averageRespirationRate: null,
    averageTemperatureC: null,
    ...(button.dataset.heartRateChangeSource === 'strava' && startBpm != null && endBpm != null
      ? { heartRateChange: { source: 'strava', startBpm, endBpm } }
      : {}),
  }
}

export type ActivityAnalysisController = {
  preview: (range: ActivityAnalysisRange) => void
  restore: () => void
  lock: (range: ActivityAnalysisRange) => void
  clear: () => void
  hasLocked: () => boolean
  dispose: () => void
}

export type ActivityRangeChange = (range: ActivityAnalysisRange | null, committed: boolean) => void

export const linkActivityAnalysis = (
  presentation: TriathlonPresentation,
  act: HTMLElement,
  analysis: HTMLElement | null,
  detail: StravaActivityDetail,
  drawing: ReturnType<typeof activityRouteDrawing>,
  onRange?: ActivityRangeChange,
): ActivityAnalysisController | null => {
  const route = detail.route
  const sport = detail.sport
  const rangeButtons = new Set<HTMLButtonElement>(
    act.querySelectorAll<HTMLButtonElement>('[data-analysis-range]'),
  )
  for (const button of analysis?.querySelectorAll<HTMLButtonElement>('[data-analysis-range]') ?? [])
    rangeButtons.add(button)
  const ranges = Array.from(rangeButtons)
    .map(analysisRangeFromButton)
    .filter((range): range is PresetActivityAnalysisRange => range != null)

  const routeSelected = act.querySelector<SVGPathElement>('.tri-route-selected')
  if (ranges.length === 0 && !routeSelected && !act.querySelector('.tri-analysis-selection'))
    return null
  const readouts = new Set(act.querySelectorAll<HTMLElement>('[data-tri-analysis-readout]'))
  for (const readout of analysis?.querySelectorAll<HTMLElement>('[data-tri-analysis-readout]') ??
    [])
    readouts.add(readout)
  for (const readout of readouts)
    for (const field of readout.querySelectorAll(
      '.tri-analysis-readout-label, .tri-analysis-readout-metrics',
    ))
      if (!field.firstChild) field.append(new Text())
  const stateHost = analysis ?? act
  const selectedKind = stateHost.dataset.selectedKind
  const selectedId = stateHost.dataset.selectedId
  const storedStartDistanceKm = analysisFinite(stateHost.dataset.selectionStartDistanceKm)
  const storedEndDistanceKm = analysisFinite(stateHost.dataset.selectionEndDistanceKm)
  const storedSelection =
    route.length >= 2 &&
    selectedKind === 'selection' &&
    storedStartDistanceKm != null &&
    storedEndDistanceKm != null
      ? activitySelectionSummary(
          route,
          analysisRouteIndex(route, storedStartDistanceKm),
          analysisRouteIndex(route, storedEndDistanceKm),
        )
      : null
  let locked: ActivityAnalysisRange | null =
    ranges.find(range => range.kind === selectedKind && range.id === selectedId) ??
    ranges.find(range => range.button.getAttribute('aria-pressed') === 'true') ??
    (storedSelection
      ? {
          ...storedSelection,
          button: null,
          kind: null,
          id: null,
          label: triText(presentation.locale, 'selection'),
        }
      : null)
  const listeners = new AbortController()
  const rangeMetrics = (range: ActivityAnalysisRange): string[] => {
    const metrics = [scrubDist(presentation, range.distanceKm, sport)]
    if (range.elevationGainM != null)
      metrics.push(`+${formatAltitude(presentation, range.elevationGainM)}`)
    if (range.averageGradePct != null && Number.isFinite(range.averageGradePct))
      metrics.push(`${range.averageGradePct.toFixed(1)}% avg grade`)
    metrics.push(clock(range.durationS))
    return metrics
  }
  const rangeReadoutMetrics = (range: ActivityAnalysisRange): string[] => {
    if (sport === 'sauna') {
      const metrics = [clock(range.durationS)]
      if (range.averageHeartRate != null)
        metrics.push(`${Math.round(range.averageHeartRate)} bpm avg`)
      const change = analysisHeartRateChangeText(range.heartRateChange)
      if (change) metrics.push(change)
      return metrics
    }
    const cadenceScale = activityCadenceScale(sport)
    const cadenceUnit = activityCadenceUnit(sport)
    const metrics = rangeMetrics(range)
    if (range.averageSpeedKph != null)
      metrics.push(analysisRate(presentation, sport, range.averageSpeedKph))
    if (range.averageWatts != null) metrics.push(`${Math.round(range.averageWatts)} W`)
    if (range.averageHeartRate != null) metrics.push(`${Math.round(range.averageHeartRate)} bpm`)
    if (range.averageCadence != null)
      metrics.push(`${Math.round(range.averageCadence * cadenceScale)} ${cadenceUnit}`)
    if (range.averageRespirationRate != null)
      metrics.push(formatRespirationRate(range.averageRespirationRate))
    if (range.averageTemperatureC != null)
      metrics.push(formatTemperature(presentation, range.averageTemperatureC))
    return metrics
  }
  const showReadout = (range: ActivityAnalysisRange | null): void => {
    const label = range
      ? (ranges.find(
          candidate =>
            candidate.kind === range.kind &&
            candidate.id === range.id &&
            candidate.button.dataset.saunaPhase != null,
        )?.label ?? range.label)
      : ''
    for (const readout of readouts) {
      const readoutLabel = readout.querySelector<HTMLElement>('.tri-analysis-readout-label')
      const readoutMetrics = readout.querySelector<HTMLElement>('.tri-analysis-readout-metrics')
      if (range) {
        if (readoutLabel) setText(readoutLabel, label)
        if (readoutMetrics) setText(readoutMetrics, rangeReadoutMetrics(range).join(' · '))
      }
      readout.dataset.visible = String(range != null)
      readout.setAttribute('aria-hidden', String(range == null))
    }
  }
  const clearRange = (committed = false): void => {
    for (const selection of act.querySelectorAll<SVGRectElement>('.tri-analysis-selection')) {
      selection.setAttribute('x', '0')
      selection.setAttribute('width', '0')
    }
    routeSelected?.setAttribute('d', '')
    onRange?.(null, committed)
  }
  const showRange = (range: ActivityAnalysisRange, committed = false): void => {
    for (const selection of act.querySelectorAll<SVGRectElement>('.tri-analysis-selection')) {
      const svg = selection.ownerSVGElement
      const domain = svg ? analysisDomainFromChart(svg) : null
      let bounds = { x: 0, width: 0 }
      if (svg && domain) {
        const viewBox = svg.viewBox.baseVal
        const start = analysisFinite(svg.dataset.domainStartX) ?? viewBox.x
        const end = analysisFinite(svg.dataset.domainEndX) ?? viewBox.x + viewBox.width
        bounds = analysisChartSelectionBounds(range, domain, { x: start, width: end - start })
      }
      const { x, width } = bounds
      selection.setAttribute('x', x.toFixed(2))
      selection.setAttribute('width', width.toFixed(2))
    }
    routeSelected?.setAttribute(
      'd',
      drawing?.rangePath(range.startDistanceKm, range.endDistanceKm) ?? '',
    )
    onRange?.(range, committed)
  }
  const showLocked = (): void => {
    if (locked) showRange(locked, true)
    else clearRange(true)
  }
  const sameRange = (
    left: ActivityAnalysisRange | null,
    right: ActivityAnalysisRange | null,
  ): boolean =>
    left != null &&
    right != null &&
    left.kind != null &&
    right.kind != null &&
    left.id != null &&
    right.id != null &&
    left.kind === right.kind &&
    left.id === right.id
  const setPreviewed = (range: ActivityAnalysisRange | null): void => {
    for (const candidate of ranges)
      candidate.button.toggleAttribute('data-analysis-preview', sameRange(candidate, range))
  }
  const setLocked = (range: ActivityAnalysisRange | null): void => {
    locked = range
    if (range?.kind && range.id) {
      stateHost.dataset.selectedKind = range.kind
      stateHost.dataset.selectedId = range.id
      delete stateHost.dataset.selectionStartDistanceKm
      delete stateHost.dataset.selectionEndDistanceKm
    } else if (range) {
      stateHost.dataset.selectedKind = 'selection'
      stateHost.dataset.selectedId = 'selection'
      stateHost.dataset.selectionStartDistanceKm = `${range.startDistanceKm}`
      stateHost.dataset.selectionEndDistanceKm = `${range.endDistanceKm}`
    } else {
      delete stateHost.dataset.selectedKind
      delete stateHost.dataset.selectedId
      delete stateHost.dataset.selectionStartDistanceKm
      delete stateHost.dataset.selectionEndDistanceKm
    }
    for (const candidate of ranges)
      candidate.button.setAttribute('aria-pressed', String(sameRange(candidate, range)))
    showReadout(range)
    showLocked()
  }
  for (const range of ranges) {
    mountWorkoutLapHover(range.button, listeners.signal)
    range.button.addEventListener(
      'pointerenter',
      () => {
        setPreviewed(range)
        showRange(range)
        showReadout(range)
      },
      { signal: listeners.signal },
    )
    range.button.addEventListener(
      'pointerleave',
      () => {
        setPreviewed(null)
        showLocked()
        showReadout(locked)
      },
      { signal: listeners.signal },
    )
    range.button.addEventListener(
      'focus',
      () => {
        setPreviewed(range)
        showRange(range)
        showReadout(range)
      },
      { signal: listeners.signal },
    )
    range.button.addEventListener(
      'blur',
      () => {
        if (range.button.matches(':hover')) return
        setPreviewed(null)
        showLocked()
        showReadout(locked)
      },
      { signal: listeners.signal },
    )
    range.button.addEventListener(
      'click',
      () => {
        if (sameRange(locked, range)) {
          setLocked(null)
        } else setLocked(range)
      },
      { signal: listeners.signal },
    )
  }
  routeSelected?.addEventListener(
    'click',
    event => {
      event.stopPropagation()
      setLocked(null)
    },
    { signal: listeners.signal },
  )
  const restoreSelection = (event: Event): void => {
    if (!(event instanceof CustomEvent) || !isRecord(event.detail)) return
    if (event.detail.selected !== true) {
      setLocked(null)
      return
    }
    const kind = typeof event.detail.kind === 'string' ? event.detail.kind : undefined
    const id = typeof event.detail.id === 'string' ? event.detail.id : undefined
    if (kind === 'selection') {
      const startDistanceKm =
        typeof event.detail.startDistanceKm === 'number' ? event.detail.startDistanceKm : null
      const endDistanceKm =
        typeof event.detail.endDistanceKm === 'number' ? event.detail.endDistanceKm : null
      if (startDistanceKm != null && endDistanceKm != null) {
        const summary = activitySelectionSummary(
          route,
          analysisRouteIndex(route, startDistanceKm),
          analysisRouteIndex(route, endDistanceKm),
        )
        if (summary) {
          setLocked({
            ...summary,
            button: null,
            kind: null,
            id: null,
            label: triText(presentation.locale, 'selection'),
          })
          return
        }
      }
    }
    setLocked(ranges.find(range => range.kind === kind && range.id === id) ?? null)
  }
  if (analysis || act.dataset.activityId)
    stateHost.addEventListener('tri:analysis-restore', restoreSelection, {
      signal: listeners.signal,
    })
  setLocked(locked)
  const controller: ActivityAnalysisController = {
    preview: range => {
      setPreviewed(range)
      showRange(range)
      showReadout(range)
    },
    restore: () => {
      setPreviewed(null)
      showLocked()
      showReadout(locked)
    },
    lock: setLocked,
    clear: () => setLocked(null),
    hasLocked: () => locked != null,
    dispose: () => {
      setPreviewed(null)
      listeners.abort()
    },
  }
  return controller
}
