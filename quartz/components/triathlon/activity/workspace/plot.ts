import type { StravaActivityDetail } from '../../../../plugins/stores/strava'
import type { TriathlonPresentation } from '../../../../util/triathlon-presentation'
import {
  zoneClock,
  scrubDist,
  cyclingWorkoutLaps,
  cyclingWorkoutPowerSummary,
  swimWorkoutLaps,
} from '../../../../util/triathlon-card'
import { triText } from '../../../../util/triathlon-i18n'
import { el, svg, setText } from '../../runtime/dom'
import { activityScrubIndexAt } from '../analysis'
import { bindActivityComparisonGraph, type ActivityComparisonScrubState } from '../comparison-graph'
import { buildActivityRangePicker } from '../range-picker'
import {
  workspaceTraceDomain,
  workspaceTracePaths,
  workspaceTraceY,
  workspaceValueAt,
  workspaceTimeline,
  workspaceLocationAt,
  type WorkspaceAxis,
  type WorkspaceTrace,
} from '../workspace-data'

export const buildWorkspacePlot = (
  d: StravaActivityDetail,
  presentation: TriathlonPresentation,
  traces: readonly WorkspaceTrace[],
  selected: ReadonlySet<string>,
  onDistance: (distanceKm: number) => void,
) => {
  const text = (key: string): string => triText(presentation.locale, key)
  const timeline = workspaceTimeline(d)
  const laps = cyclingWorkoutLaps(d)
  const swimLaps = new Map(
    (d.sport === 'swim' ? swimWorkoutLaps(d) : []).map(lap => [lap.range.id, lap]),
  )
  const swimPaceTrace = traces.find(trace => trace.id === 'swim-pace')
  const lapColor = `color-mix(in srgb, var(--tri-${d.sport === 'swim' ? 'swim' : 'bike'}) 55%, var(--dark))`
  let axis: WorkspaceAxis = 'time'
  let range: StravaActivityDetail['analysisRanges'][number] | null = null
  const state: ActivityComparisonScrubState = { fraction: 0, selectedFraction: 0 }
  const maxTime = Math.max(
    d.elapsedTimeS,
    ...traces.map(trace => trace.samples.at(-1)?.elapsedS ?? 0),
    1,
  )
  const maxDistance = Math.max(
    d.distanceKm,
    ...traces.map(trace => trace.samples.at(-1)?.distanceKm ?? 0),
  )
  const hasDistance = timeline.some(point => point.distanceKm > 0)
  const axes = el('div', 'tri-workspace-switches', undefined, {
    role: 'group',
    'aria-label': text('graph axis'),
  })
  const plotPanel = el('div', 'tri-workspace-plot-panel', undefined, {
    role: 'region',
    'aria-label': text('activity graph axes'),
    tabindex: '0',
  })
  const scrollHint = el('span', 'tri-workspace-scroll-hint', text('scroll to see all axes'))
  scrollHint.hidden = true
  const readout = el('div', 'tri-workspace-position')
  const position = el('span', 'tri-workspace-location')
  const currentValues = el('div', 'tri-workspace-values')
  const slot = (id: string, color: string) => {
    const item = el('span', 'tri-workspace-current-value', '—', { 'data-cursor-trace': id })
    item.style.setProperty('--trace-color', color)
    currentValues.append(item)
    return item
  }
  let lapPower: HTMLElement | null = null
  let lapPace: HTMLElement | null = null
  let readings: { trace: WorkspaceTrace; item: HTMLElement; label: string }[] = []
  readout.append(position, currentValues)
  const chart = el('div', 'tri-workspace-chart')
  const startAxes = el('div', 'tri-workspace-y-axes tri-workspace-y-axes--start')
  const endAxes = el('div', 'tri-workspace-y-axes tri-workspace-y-axes--end')
  const graph = svg('svg', {
    class: 'tri-workspace-graph',
    viewBox: '0 0 100 100',
    preserveAspectRatio: 'none',
    role: 'slider',
    tabindex: 0,
    'aria-label': text('activity graph'),
    'aria-valuemin': 0,
    'aria-valuemax': 100,
    'aria-valuenow': 0,
  })
  const grid = svg('g', { class: 'tri-workspace-grid' })
  for (const y of [0, 25, 50, 75, 100]) grid.append(svg('line', { x1: 0, x2: 100, y1: y, y2: y }))
  const lines = svg('g', { class: 'tri-workspace-traces' })
  const lapBands = svg('g', { class: 'tri-workspace-laps' })
  const bands = new Map<string, SVGElement>()
  lapBands.style.setProperty(
    '--tri-workspace-lap-color',
    d.sport === 'swim' ? 'var(--tri-swim)' : 'var(--tri-bike)',
  )
  const lapAverage = svg('line', {
    class: 'tri-workspace-lap-average',
    x1: 0,
    x2: 100,
    y1: 100,
    y2: 100,
  })
  const lapHighlight = svg('rect', { class: 'tri-workspace-lap-highlight' })
  const cursor = svg('line', { class: 'tri-workspace-cursor', x1: 0, x2: 0, y1: 0, y2: 100 })
  graph.append(lapBands, grid, lines, lapAverage, lapHighlight, cursor)
  const lapLabels = el('div', 'tri-workspace-lap-labels', undefined, { 'aria-hidden': 'true' })
  const fitLapLabels = (): void => {
    lapLabels.hidden = lapLabels.childElementCount === 0
    if (lapLabels.hidden) return
    let visible = 0
    for (const label of lapLabels.querySelectorAll<HTMLElement>('span')) {
      const textRange = document.createRange()
      textRange.selectNodeContents(label)
      const fits =
        textRange.getBoundingClientRect().width + 8 <= label.getBoundingClientRect().width
      label.style.visibility = fits ? '' : 'hidden'
      if (fits) visible++
    }
    lapLabels.hidden = visible === 0
  }
  const ticks = el('div', 'tri-workspace-ticks')
  const plotHead = el('div', 'tri-workspace-plot-head')
  const lapStats = el('div', 'tri-workspace-lap-stats')
  plotHead.append(readout, axes, lapStats)
  chart.append(plotHead, startAxes, graph, endAxes, lapLabels, ticks)
  plotPanel.append(chart)
  const bounds = (): [number, number] =>
    axis === 'time'
      ? [range?.startElapsedS ?? 0, range?.endElapsedS ?? maxTime]
      : [range?.startDistanceKm ?? 0, range?.endDistanceKm ?? maxDistance]
  const formatAxis = (value: number): string =>
    axis === 'time' ? zoneClock(value) : scrubDist(presentation, value, d.sport)
  const sampleAt = (fraction: number): { elapsedS: number; distanceKm: number } => {
    const [start, end] = bounds()
    const position = start + fraction * (end - start)
    return workspaceLocationAt(timeline, axis, position)
  }
  const show = (fraction: number): void => {
    state.fraction = fraction
    const point = sampleAt(fraction)
    const location = `${zoneClock(point.elapsedS)}${hasDistance ? ` · ${scrubDist(presentation, point.distanceKm, d.sport)}` : ''}`
    const lap = laps.find(
      lap =>
        point.elapsedS >= lap.range.startElapsedS &&
        (point.elapsedS < lap.range.endElapsedS ||
          (lap === laps.at(-1) && point.elapsedS === lap.range.endElapsedS)),
    )
    const lapLabel = lap ? `${text('lap')} ${lap.index}` : ''
    setText(position, `${location}${lap ? ` · ${lapLabel}` : ''}`)
    const descriptions = [location]
    if (lap) descriptions.push(lapLabel)
    const write = (item: HTMLElement, label: string, formatted: string): void => {
      const description = `${label} ${formatted}`
      setText(item, formatted)
      if (item.title !== description) {
        item.title = description
        item.setAttribute('aria-label', description)
      }
      descriptions.push(description)
    }
    if (lapPower) {
      lapPower.style.visibility = lap?.powerWatts == null ? 'hidden' : ''
      if (lap?.powerWatts != null)
        write(lapPower, `${lapLabel} ${text('average power')}`, `${Math.round(lap.powerWatts)} W`)
    }
    if (lapPace && swimPaceTrace) {
      const swimLap = lap ? swimLaps.get(lap.range.id) : undefined
      lapPace.style.visibility = swimLap ? '' : 'hidden'
      if (swimLap)
        write(lapPace, `${lapLabel} ${text('pace')}`, swimPaceTrace.format(swimLap.paceS))
    }
    for (const { trace, item, label } of readings) {
      const value = workspaceValueAt(trace, point.elapsedS)
      write(item, label, value == null ? '—' : trace.format(value))
    }
    // Move the highlight alone. Toggling data-active on bands invalidates page-wide :has() rules.
    const activeBand = lap && bands.get(lap.range.id)
    lapHighlight.style.display = activeBand ? '' : 'none'
    for (const attribute of ['x', 'y', 'width', 'height']) {
      const value = activeBand?.getAttribute(attribute)
      if (value != null) lapHighlight.setAttribute(attribute, value)
    }
    const x = (fraction * 100).toFixed(3)
    cursor.setAttribute('x1', x)
    cursor.setAttribute('x2', x)
    graph.setAttribute('aria-valuenow', `${Math.round(fraction * 100)}`)
    graph.setAttribute('aria-valuetext', descriptions.join(' · '))
    onDistance(point.distanceKm)
  }
  const draw = (): void => {
    const [start, end] = bounds()
    const visibleLaps = laps.filter(lap => {
      const left = axis === 'time' ? lap.range.startElapsedS : lap.range.startDistanceKm
      const right = axis === 'time' ? lap.range.endElapsedS : lap.range.endDistanceKm
      return right > start && left < end
    })
    const lapSummary = cyclingWorkoutPowerSummary(visibleLaps)
    const swimPaceDomain =
      swimPaceTrace && selected.has(swimPaceTrace.id) ? workspaceTraceDomain(swimPaceTrace) : null
    // Rebuild slots only when the graph changes. Even missing lap values keep their space.
    currentValues.replaceChildren()
    // At the right endpoint the cursor can select the next lap outside the drawn range.
    lapPower = laps.some(lap => lap.powerWatts != null) ? slot('laps', lapColor) : null
    lapPace = swimPaceDomain && swimLaps.size ? slot('laps', lapColor) : null
    readings = traces
      .filter(trace => selected.has(trace.id))
      .map(trace => {
        const source = trace.source ?? (trace.estimated ? text('Garden estimate') : '')
        const label = text(trace.label) + (source ? ' · ' + source : '')
        return { trace, item: slot(trace.id, trace.color), label }
      })
    lapBands.replaceChildren()
    bands.clear()
    lapLabels.replaceChildren()
    lapLabels.hidden = !visibleLaps.length
    lapAverage.style.display = lapSummary ? '' : 'none'
    lapStats.replaceChildren()
    if (lapSummary) {
      const y = 100 - (lapSummary.average / lapSummary.maximum) * 100
      lapAverage.setAttribute('y1', String(y))
      lapAverage.setAttribute('y2', String(y))
      lapStats.append(
        ...[
          `${text('highest')} ${Math.round(lapSummary.highest)} W`,
          `${text('avg')} ${Math.round(lapSummary.average)} W`,
          `${text('lowest')} ${Math.round(lapSummary.lowest)} W`,
        ].map(value => el('span', undefined, value)),
      )
      lapStats.title = `${text('Laps').toLocaleLowerCase()} · ${text('average power')}`
    }
    for (const lap of visibleLaps) {
      const lapStart = axis === 'time' ? lap.range.startElapsedS : lap.range.startDistanceKm
      const lapEnd = axis === 'time' ? lap.range.endElapsedS : lap.range.endDistanceKm
      const left = Math.max(start, lapStart)
      const right = Math.min(end, lapEnd)
      if (right <= left) continue
      const x = ((left - start) / (end - start)) * 100
      const width = ((right - left) / (end - start)) * 100
      const swimLap = swimLaps.get(lap.range.id)
      const height =
        swimLap && swimPaceDomain
          ? 100 - workspaceTraceY(swimLap.paceS, swimPaceDomain)
          : lapSummary && lap.powerWatts != null
            ? (lap.powerWatts / lapSummary.maximum) * 100
            : 0
      const band = svg('rect', {
        x,
        y: 100 - height,
        width,
        height,
        'data-lap': lap.range.id,
        'data-lap-watts': lap.powerWatts ?? '',
        'data-lap-pace': swimLap?.paceS ?? '',
        class: 'tri-workspace-lap',
      })
      const title = svg('title', {})
      title.textContent = `${text('lap')} ${lap.index} · ${zoneClock(lap.range.durationS)}${swimLap && swimPaceTrace ? ` · ${swimPaceTrace.format(swimLap.paceS)}` : lap.powerWatts == null ? '' : ` · ${Math.round(lap.powerWatts)} W`}`
      band.append(title)
      if (height > 0) bands.set(lap.range.id, band)
      lapBands.append(band, svg('line', { x1: x, x2: x, y1: 0, y2: 100 }))
      lapLabels.append(
        el('span', undefined, String(lap.index), {
          style: `inset-inline-start:${x + width / 2}%;inline-size:${width}%`,
        }),
      )
    }
    startAxes.replaceChildren()
    endAxes.replaceChildren()
    const addAxis = (
      parent: HTMLElement,
      trace: Pick<WorkspaceTrace, 'id' | 'label' | 'format'> &
        Partial<Pick<WorkspaceTrace, 'color'>>,
      low: number,
      high: number,
    ): void => {
      const label = `${text(trace.label)} ${text('graph axis')}`
      const verticalAxis = el('div', 'tri-workspace-y-axis', undefined, {
        role: 'group',
        'data-axis-trace': trace.id,
        'aria-label': label,
        title: label,
      })
      const scale = el('div', 'tri-workspace-y-ticks')
      if (trace.color) verticalAxis.style.setProperty('--trace-color', trace.color)
      const fractions = low === high ? [0.5] : [0, 0.25, 0.5, 0.75, 1]
      const labels = fractions.map(fraction => {
        const formatted = trace.format(high - fraction * (high - low))
        return formatted.match(/^[+-]?\d[\d,]*(?::\d{2})*(?:\.\d+)?/)?.[0] ?? formatted
      })
      verticalAxis.style.setProperty(
        '--tri-workspace-axis-chars',
        String(Math.max(...labels.map(value => value.length))),
      )
      scale.append(
        ...fractions.map((fraction, index) =>
          el('span', undefined, labels[index], { style: `inset-block-start: ${fraction * 100}%` }),
        ),
      )
      verticalAxis.append(scale)
      parent.append(verticalAxis)
    }
    const activeTraces = [...selected].flatMap(id => traces.filter(trace => trace.id === id))
    const firstTrace = activeTraces[0]
    if (firstTrace) addAxis(startAxes, firstTrace, ...workspaceTraceDomain(firstTrace))
    if (lapSummary)
      addAxis(
        endAxes,
        {
          id: 'laps',
          label: 'lap average power',
          color: lapColor,
          format: value => `${Math.round(value)} W`,
        },
        0,
        lapSummary.maximum,
      )
    const axisGroups = new Set(firstTrace ? [firstTrace.axisGroup ?? firstTrace.id] : [])
    for (const trace of activeTraces.slice(1)) {
      const group = trace.axisGroup ?? trace.id
      if (axisGroups.has(group)) continue
      axisGroups.add(group)
      const side = startAxes.childElementCount <= endAxes.childElementCount ? startAxes : endAxes
      addAxis(side, trace, ...workspaceTraceDomain(trace))
    }
    lines.replaceChildren()
    for (const trace of traces) {
      if (!selected.has(trace.id)) continue
      const paths = workspaceTracePaths(trace, axis, start, end)
      const group = svg('g', { 'data-overlay': trace.id, style: `--trace-color: ${trace.color}` })
      if (trace.id === 'elevation')
        group.append(svg('path', { class: 'tri-workspace-elevation', d: paths.area }))
      group.append(svg('path', { class: 'tri-workspace-line', d: paths.line }))
      lines.append(group)
    }
    ticks.replaceChildren(
      ...[0, 0.25, 0.5, 0.75, 1].map(fraction =>
        el('span', undefined, formatAxis(start + fraction * (end - start))),
      ),
    )
    fitLapLabels()
    show(state.selectedFraction ?? state.fraction)
  }
  const axisButtons = new Map<WorkspaceAxis, HTMLElement>()
  for (const mode of ['time', 'distance'] satisfies WorkspaceAxis[]) {
    const button = el('button', undefined, text(mode), {
      type: 'button',
      'data-workspace-axis': mode,
      'aria-pressed': String(mode === axis),
      ...(mode === 'distance' && !hasDistance ? { disabled: '' } : {}),
    })
    axisButtons.set(mode, button)
    axes.append(button)
  }
  const rangePicker = buildActivityRangePicker(d, text, nextRange => {
    range = nextRange
    axisButtons
      .get('distance')
      ?.toggleAttribute(
        'disabled',
        !hasDistance || (range != null && range.endDistanceKm <= range.startDistanceKm),
      )
    if (axis === 'distance' && range && range.endDistanceKm <= range.startDistanceKm) {
      axis = 'time'
      for (const [key, item] of axisButtons) item.setAttribute('aria-pressed', String(key === axis))
    }
    state.selectedFraction = 0
    draw()
  })
  const cleanupGraph = bindActivityComparisonGraph(
    graph,
    state,
    show,
    (_source, restore) => restore(),
    (_source, restore) => restore(),
    () => {},
    0.005,
  )
  const resize = new ResizeObserver(() => {
    fitLapLabels()
    scrollHint.hidden = chart.scrollWidth <= plotPanel.clientWidth
  })
  resize.observe(plotPanel)
  resize.observe(chart)

  return {
    plotPanel,
    scrollHint,
    rangePicker: rangePicker.element,
    draw,
    setAxis(nextAxis: WorkspaceAxis) {
      axis = nextAxis
      for (const [key, item] of axisButtons) item.setAttribute('aria-pressed', String(key === axis))
      draw()
    },
    onScrub: (distanceKm: number) => {
      const [start, end] = bounds()
      const index = activityScrubIndexAt(d.route, distanceKm)
      const point = d.route[index]
      const position = axis === 'time' ? point?.elapsedS : distanceKm
      if (position == null) return
      show(Math.min(1, Math.max(0, (position - start) / Math.max(end - start, 0.001))))
    },
    onLeave: () => show(state.selectedFraction ?? state.fraction),

    dispose() {
      resize.disconnect()
      cleanupGraph()
      rangePicker.dispose()
    },
  }
}
