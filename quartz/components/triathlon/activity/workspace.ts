import type { StravaActivityDetail } from '../../../plugins/stores/strava'
import type { TriathlonContext } from '../runtime/context'
import { zoneClock, scrubDist, activityAnalysisAvailable } from '../../../util/triathlon-card'
import { triText } from '../../../util/triathlon-i18n'
import { myWindsockLogoLink } from '../../../util/triathlon-mywindsock'
import { gpsSegments } from '../maps/model'
import { el } from '../runtime/dom'
import { mountActivityComparisonMap, type ActivityComparisonMapController } from './comparison-map'
import { buildActivityMapControls } from './map-controls'
import { loadMyWindsockGraphs } from './mywindsock-graphs'
import { workspaceTraces, myWindsockWorkspaceTraces, type WorkspaceTrace } from './workspace-data'
import { buildWorkspacePlot } from './workspace/plot'

const buildWorkspace = (
  host: HTMLElement,
  activity: StravaActivityDetail,
  context: TriathlonContext,
): (() => void) => {
  const presentation = context.presentation
  const text = (key: string): string => triText(presentation.locale, key)
  const d = activity
  const traces = workspaceTraces(d, presentation)
  const hasGps = gpsSegments(d).length > 0
  const selected = new Set<string>(traces.length ? [traces[0].id] : [])
  if (d.analyses.native.myWindsockArchive && traces.some(trace => trace.id === 'wind'))
    selected.add('wind')
  let map: ActivityComparisonMapController | null = null
  const header = el('div', 'tri-workspace-summary')
  header.append(
    el(
      'span',
      undefined,
      `${scrubDist(presentation, d.distanceKm, d.sport)} · ${zoneClock(d.elapsedTimeS)} ${text('elapsed time')}`,
    ),
  )
  const toolbar = el('div', 'tri-workspace-toolbar')
  const stage = el('div', 'tri-workspace-stage')
  const mapPanel = el('div', 'tri-workspace-map-panel')
  const mapHost = el('div', 'tri-workspace-map', undefined, {
    'aria-label': text('activity route'),
  })
  const attribution = el('div', 'tri-workspace-attribution')
  attribution.append(
    el('a', undefined, '© Mapbox', {
      href: 'https://www.mapbox.com/about/maps/',
      target: '_blank',
      rel: 'noopener',
    }),
    el('a', undefined, '© OpenStreetMap', {
      href: 'https://www.openstreetmap.org/copyright',
      target: '_blank',
      rel: 'noopener',
    }),
  )
  const mapControls = buildActivityMapControls(text)
  mapPanel.append(mapHost, mapControls.element, attribution)
  const controls = el('div', 'tri-workspace-trace-controls', undefined, {
    role: 'group',
    'aria-label': text('graph overlays'),
  })
  const addTraceControls = (additions: WorkspaceTrace[]): void => {
    for (const trace of additions) {
      if (trace.id === 'elevation') continue
      const button = el('button', 'tri-workspace-trace-toggle', undefined, {
        type: 'button',
        'data-workspace-trace': trace.id,
        'aria-pressed': String(selected.has(trace.id)),
        'aria-label': text(trace.label).toLocaleLowerCase(),
        ...(trace.source || trace.estimated
          ? { title: trace.source ?? text('Garden estimate') }
          : {}),
      })
      button.style.setProperty('--trace-color', trace.color)
      const label = el('span', 'tri-workspace-trace-label', text(trace.label).toLocaleLowerCase())
      button.append(label)
      controls.append(button)
    }
  }
  addTraceControls(traces)

  const plot = buildWorkspacePlot(d, presentation, traces, selected, distanceKm =>
    map?.showCursors(distanceKm),
  )
  toolbar.append(header, plot.rangePicker)
  stage.append(plot.plotPanel, plot.scrollHint, controls)
  host.append(toolbar)
  if (hasGps) host.append(mapPanel)
  host.append(stage)
  const archiveReference = d.analyses.native.myWindsockArchive
  const windRequest = new AbortController()
  const windFooter = el('div', 'tri-workspace-wind-footer')
  const windStatus = el('span', 'tri-workspace-wind-status', 'Loading wind overlays…', {
    role: 'status',
    'aria-live': 'polite',
  })
  const windRetry = el('button', 'tri-workspace-wind-retry', 'Retry overlays', {
    type: 'button',
    'data-workspace-wind-load': '',
  })
  windRetry.hidden = true
  const windCredit = myWindsockLogoLink(
    { el, add: (parent, ...children) => parent.append(...children) },
    d.id,
    'tri-workspace-wind-credit',
  )
  const windCaptured = el('time', 'tri-workspace-wind-captured')
  windFooter.append(windStatus, windRetry, windCredit, windCaptured)
  if (archiveReference) host.append(windFooter)
  let windLoading = false
  let windLoaded = false
  const loadWind = async (): Promise<void> => {
    if (!archiveReference || windLoading || windLoaded) return
    windLoading = true
    windStatus.hidden = false
    windStatus.textContent = 'Loading wind overlays…'
    windFooter.setAttribute('aria-busy', 'true')
    windRetry.hidden = true
    try {
      const archive = await loadMyWindsockGraphs(archiveReference, windRequest.signal)
      if (windRequest.signal.aborted || !host.isConnected) return
      const additions = myWindsockWorkspaceTraces(archive, d, presentation)
      traces.push(...additions)
      for (const group of ['mywindsock-cda', 'elevation']) {
        const members = traces.filter(trace => trace.axisGroup === group)
        let low = Infinity,
          high = -Infinity
        for (const trace of members)
          for (const sample of trace.samples) {
            if (sample.value == null) continue
            low = Math.min(low, sample.value)
            high = Math.max(high, sample.value)
          }
        if (Number.isFinite(low)) for (const trace of members) trace.domain = [low, high]
      }
      for (const trace of additions)
        if (trace.label === 'Feels Like elevation') selected.add(trace.id)
      addTraceControls(additions)
      windLoaded = true
      windStatus.textContent = additions.length ? '' : 'No wind overlays available'
      windStatus.hidden = additions.length > 0
      windCaptured.setAttribute('datetime', archive.capturedAt)
      windCaptured.textContent = `captured ${archive.capturedAt.slice(0, 10)}`
      windCaptured.title = `Captured ${archive.capturedAt}. Native chart traces use their own elapsed clock; distance follows the recorded route clock.`
      plot.draw()
    } catch (error) {
      if (windRequest.signal.aborted || !host.isConnected) return
      windStatus.hidden = false
      windStatus.textContent = error instanceof Error ? error.message : 'Wind archive unavailable.'
      windRetry.hidden = false
    } finally {
      windLoading = false
      windFooter.removeAttribute('aria-busy')
    }
  }
  if (!traces.length)
    host.append(el('p', 'tri-workspace-note', text('No recorded telemetry for this activity.')))
  const onClick = (event: MouseEvent): void => {
    if (!(event.target instanceof Element)) return
    const button = event.target.closest<HTMLButtonElement>('button')
    if (!button || !host.contains(button)) return
    if (button.hasAttribute('data-workspace-wind-load')) void loadWind()
    const traceId = button.dataset.workspaceTrace
    if (traceId && traceId !== 'elevation') {
      if (selected.has(traceId)) selected.delete(traceId)
      else selected.add(traceId)
      button.setAttribute('aria-pressed', String(selected.has(traceId)))
      plot.draw()
    }
    const nextAxis = button.dataset.workspaceAxis
    if (nextAxis === 'time' || nextAxis === 'distance') plot.setAxis(nextAxis)
  }
  host.addEventListener('click', onClick)
  plot.draw()
  if (archiveReference) void loadWind()
  if (hasGps)
    map = mountActivityComparisonMap(mapHost, [d], {
      unavailableText: text('map unavailable'),
      distance: presentation.distance,
      onScrub: plot.onScrub,
      onLeave: plot.onLeave,
    })
  return () => {
    windRequest.abort()
    plot.dispose()
    map?.destroy()
    host.removeEventListener('click', onClick)
    mapControls.dispose()
  }
}

export const setupActivityWorkspace = (context: TriathlonContext): (() => void) => {
  type WorkspaceView = {
    button: HTMLButtonElement
    owner: HTMLElement
    region: HTMLElement
    siblings: HTMLElement[]
    scrollHost: HTMLElement | null
    scrollTop: number
    dispose: (() => void) | null
    observer: MutationObserver
  }
  let active: WorkspaceView | null = null
  let loadingButton: HTMLButtonElement | null = null
  let generation = 0
  let pendingUpdate = Promise.resolve()
  let moving: {
    transition: ViewTransition
    surface: HTMLElement
    head: HTMLElement | null
  } | null = null
  const clearTransition = (): void => {
    moving?.surface.removeAttribute('data-activity-transition')
    moving?.head?.removeAttribute('data-activity-transition-head')
    document.documentElement.classList.remove('tri-activity-transition')
    moving = null
  }
  const morph = async (owner: HTMLElement, update: () => void, animate: boolean): Promise<void> => {
    moving?.transition.skipTransition()
    await pendingUpdate
    clearTransition()
    if (
      !animate ||
      !owner.isConnected ||
      window.matchMedia('(prefers-reduced-motion: reduce)').matches ||
      typeof document.startViewTransition !== 'function'
    ) {
      update()
      return
    }
    const surface = owner.closest<HTMLElement>('.tri-analytics') ?? owner
    const head = owner.querySelector<HTMLElement>(':scope > .tri-pop-head, :scope > .tri-act-head')
    surface.setAttribute('data-activity-transition', '')
    head?.setAttribute('data-activity-transition-head', '')
    document.documentElement.classList.add('tri-activity-transition')
    const transition = document.startViewTransition(update)
    moving = { transition, surface, head }
    pendingUpdate = transition.updateCallbackDone.catch(() => undefined)
    void transition.ready.catch(() => undefined)
    void transition.finished
      .catch(() => undefined)
      .then(() => {
        if (moving?.transition === transition) clearTransition()
      })
    await pendingUpdate
  }
  const close = async (animate = false, restoreFocus = false): Promise<void> => {
    generation += 1
    loadingButton?.removeAttribute('aria-busy')
    loadingButton = null
    const view = active
    active = null
    if (!view) return
    view.observer.disconnect()
    await morph(
      view.owner,
      () => {
        view.dispose?.()
        view.region.remove()
        for (const sibling of view.siblings) sibling.removeAttribute('data-workspace-hidden')
        view.owner.classList.remove('tri-activity-analysis-open')
        view.button.setAttribute('aria-expanded', 'false')
        view.button.removeAttribute('aria-controls')
        if (view.scrollHost) view.scrollHost.scrollTop = view.scrollTop
        if (restoreFocus && view.button.isConnected) view.button.focus({ preventScroll: true })
      },
      animate,
    )
  }
  const open = async (button: HTMLButtonElement, animate: boolean): Promise<void> => {
    if (active?.button === button || loadingButton === button) {
      await close(animate, true)
      return
    }
    await close()
    const id = button.dataset.activityAnalyze
    const owner =
      button.closest<HTMLElement>('.tri-act') ?? button.closest<HTMLElement>('.tri-pop-card')
    const path =
      button.closest<HTMLElement>('[data-detail-path]')?.dataset.detailPath ??
      context.root?.dataset.detailPath ??
      '/static/strava-detail.json'
    if (!id || !path || !owner) return
    loadingButton = button
    button.setAttribute('aria-busy', 'true')
    const request = ++generation
    const result = await context.resources.detail.load(path)
    if (context.signal.aborted || !owner.isConnected || request !== generation) return
    button.removeAttribute('aria-busy')
    loadingButton = null
    const activity = result.status === 'ready' ? result.value.details[id] : null
    if (activity && !activityAnalysisAvailable(activity)) {
      button.disabled = true
      button.title = context.formatter.text('No recorded telemetry for this activity.')
      return
    }
    const region = el('section', 'tri-workspace', undefined, {
      id: `tri-workspace-${id}`,
      'aria-label': context.formatter.text('activity analysis'),
      tabindex: '-1',
    })
    const content = el('div', 'tri-workspace-content')
    region.append(content)
    const head = owner.querySelector(':scope > .tri-pop-head, :scope > .tri-act-head')
    const siblings = Array.from(owner.children).filter(
      (child): child is HTMLElement => child instanceof HTMLElement && child !== head,
    )
    const scrollHost = owner.closest<HTMLElement>('.tri-ana-body')
    const observer = new MutationObserver(() => {
      if (active?.owner === owner && !owner.isConnected) void close()
    })
    if (owner.parentElement) observer.observe(owner.parentElement, { childList: true })
    const view: WorkspaceView = {
      button,
      owner,
      region,
      siblings,
      scrollHost,
      scrollTop: scrollHost?.scrollTop ?? 0,
      dispose: null,
      observer,
    }
    active = view
    await morph(
      owner,
      () => {
        if (active !== view || context.signal.aborted) return
        for (const sibling of siblings) sibling.setAttribute('data-workspace-hidden', '')
        owner.classList.add('tri-activity-analysis-open')
        owner.append(region)
        button.setAttribute('aria-expanded', 'true')
        button.setAttribute('aria-controls', region.id)
        if (scrollHost) scrollHost.scrollTop = 0
        if (activity) view.dispose = buildWorkspace(content, activity, context)
        else content.textContent = context.formatter.text('activity data unavailable')
        region.focus({ preventScroll: true })
      },
      animate,
    )
  }
  const onClick = (event: MouseEvent): void => {
    if (!(event.target instanceof Element)) return
    const button = event.target.closest<HTMLButtonElement>('[data-activity-analyze]')
    if (!button) {
      if (event.target.closest('.tri-ana-close, .tri-ana-back')) void close()
      return
    }
    if (button.disabled) return
    event.stopPropagation()
    void open(button, event.detail > 0)
  }
  const onKey = (event: KeyboardEvent): void => {
    if (
      event.key !== 'Escape' ||
      !active ||
      !(event.target instanceof Node) ||
      !active.owner.contains(event.target)
    )
      return
    if (active.region.querySelector('.tri-workspace-range .g-select-trigger[aria-expanded="true"]'))
      return
    event.preventDefault()
    event.stopImmediatePropagation()
    void close(false, true)
  }
  const onPresentationChange = (): void => {
    void close()
  }
  context.scope.addEventListener('click', onClick)
  context.scope.addEventListener('keydown', onKey, true)
  window.addEventListener('tri:unit', onPresentationChange)
  window.addEventListener('tri:locale', onPresentationChange)
  return () => {
    void close()
    moving?.transition.skipTransition()
    context.scope.removeEventListener('click', onClick)
    context.scope.removeEventListener('keydown', onKey, true)
    window.removeEventListener('tri:unit', onPresentationChange)
    window.removeEventListener('tri:locale', onPresentationChange)
  }
}
