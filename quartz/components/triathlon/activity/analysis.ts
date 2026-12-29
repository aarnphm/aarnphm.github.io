import type { StravaActivityDetail } from '../../../plugins/stores/strava'
import type { TriathlonPresentation } from '../../../util/triathlon-presentation'
import {
  type ActivityAnalysisChartDomain,
  activityRouteDrawing,
  activitySelectionSummary,
  analysisDomainFraction,
  analysisDomainValueAt,
} from '../../../util/triathlon-card'
import { triText } from '../../../util/triathlon-i18n'
import { el, setText } from '../runtime/dom'
import {
  type ActivityAnalysisController,
  type ActivityAnalysisRange,
  type ActivityRangeChange,
  analysisDomainFromChart,
  linkActivityAnalysis,
} from './analysis/ranges'

export {
  analysisFinite,
  analysisRate,
  analysisRouteIndex,
  type ActivityAnalysisController,
  type ActivityAnalysisRange,
  type ActivityRangeChange,
} from './analysis/ranges'

export type ScrubSurface = {
  wrap: HTMLElement
  samples: readonly ActivityScrubSample[]
  fmt: (index: number) => string
  onHover?: (index: number) => void
}

export type ActivityScrubSample = { d: number; elapsedS: number }

export const activityScrubCursorX = (
  sample: ActivityScrubSample,
  domain: ActivityAnalysisChartDomain,
): number =>
  analysisDomainFraction(domain, 'startElapsedS' in domain ? sample.elapsedS : sample.d) * 100

export const activityScrubIndexAt = (
  samples: readonly ActivityScrubSample[],
  target: number,
): number => {
  if (samples.length === 0) return -1
  let low = 0
  let high = samples.length
  while (low < high) {
    const middle = low + Math.floor((high - low) / 2)
    if (samples[middle].d < target) low = middle + 1
    else high = middle
  }
  if (low === 0) return 0
  if (low >= samples.length) return samples.length - 1
  return target - samples[low - 1].d <= samples[low].d - target ? low - 1 : low
}

export const activityScrubElapsedIndexAt = (
  samples: readonly ActivityScrubSample[],
  elapsedS: number,
): number => {
  if (samples.length === 0) return -1
  let low = 0
  let high = samples.length
  while (low < high) {
    const middle = low + Math.floor((high - low) / 2)
    if (samples[middle].elapsedS < elapsedS) low = middle + 1
    else high = middle
  }
  if (low === 0) return 0
  if (low >= samples.length) return samples.length - 1
  return elapsedS - samples[low - 1].elapsedS <= samples[low].elapsedS - elapsedS ? low - 1 : low
}

export const activityScrubKeyboardIndex = (
  samples: readonly ActivityScrubSample[],
  elapsedS: number,
  key: string,
): number | null => {
  if (samples.length === 0) return null
  const current = activityScrubElapsedIndexAt(samples, elapsedS)
  if (key === 'Home') return 0
  if (key === 'End') return samples.length - 1
  if (key === 'ArrowLeft' || key === 'ArrowDown') return Math.max(0, current - 1)
  if (key === 'ArrowRight' || key === 'ArrowUp') return Math.min(samples.length - 1, current + 1)
  return null
}

export const linkScrub = (
  presentation: TriathlonPresentation,
  act: HTMLElement,
  surfaces: ScrubSurface[],
  detail: StravaActivityDetail,
  analysisOverride?: HTMLElement | null,
  onRange?: ActivityRangeChange,
): ActivityAnalysisController | null => {
  const route = detail.route
  const marker = act.querySelector<SVGElement>('.tri-route-cursor')
  const drawing = marker ? activityRouteDrawing(detail) : null
  const analysis = analysisOverride ?? act.querySelector<HTMLElement>('[data-tri-analysis]')
  const rangeController = linkActivityAnalysis(
    presentation,
    act,
    analysis,
    detail,
    drawing,
    onRange,
  )
  const resolved: {
    wrap: HTMLElement
    svgEl: SVGSVGElement
    cursor: SVGElement
    readout: HTMLElement
    samples: readonly ActivityScrubSample[]
    fmt: ScrubSurface['fmt']
    onHover: ScrubSurface['onHover']
  }[] = []
  for (const s of surfaces) {
    if (s.samples.length < 2) continue
    const svgEl = s.wrap.querySelector<SVGSVGElement>('.tri-elev')
    const cursor = svgEl?.querySelector<SVGElement>('.tri-elev-cursor')
    if (!svgEl || !cursor) continue
    const readout = el('div', 'tri-fig-readout')
    // Keep the first scrub on the same text-only path as later samples.
    readout.append(new Text())
    const readoutHost =
      (s.wrap.dataset.triTrace
        ? s.wrap.querySelector<HTMLElement>(':scope > .tri-elev-cap')
        : null) ?? s.wrap
    readoutHost.appendChild(readout)
    resolved.push({
      wrap: s.wrap,
      svgEl,
      cursor,
      readout,
      samples: s.samples,
      fmt: s.fmt,
      onHover: s.onHover,
    })
  }
  if (resolved.length === 0) return rangeController
  const runWalk = act.querySelector<SVGSVGElement>('.tri-run-walk')
  const runWalkCursor = runWalk?.querySelector<SVGElement>('.tri-chart-cursor')
  const runWalkDomain = runWalk ? analysisDomainFromChart(runWalk) : null
  const listeners = new AbortController()
  const frameCleanups: (() => void)[] = []
  const indexAt = (clientX: number, surface: (typeof resolved)[number]): number => {
    const { svgEl, samples } = surface
    const r = svgEl.getBoundingClientRect()
    const fraction = Math.min(1, Math.max(0, (clientX - r.left) / r.width))
    const domain = analysisDomainFromChart(svgEl) ?? {
      startDistanceKm: samples[0].d,
      endDistanceKm: samples.at(-1)?.d ?? samples[0].d,
    }
    return activityScrubIndexAt(samples, analysisDomainValueAt(domain, fraction))
  }
  for (const surf of resolved) {
    let pendingX: number | null = null
    let frame: number | null = null
    frameCleanups.push(() => {
      if (frame != null) window.cancelAnimationFrame(frame)
      frame = null
    })
    let drag: {
      pointerId: number
      startClientX: number
      anchorIndex: number
      range: ActivityAnalysisRange | null
    } | null = null
    const show = (clientX: number, sampleIndex = indexAt(clientX, surf)) => {
      const sample = surf.samples[sampleIndex]
      surf.onHover?.(sampleIndex)
      const routeIndex = route.length > 0 ? activityScrubElapsedIndexAt(route, sample.elapsedS) : -1
      const routePoint = route[routeIndex]
      if (drag && routePoint) {
        const nextRange =
          Math.abs(clientX - drag.startClientX) >= 3
            ? activitySelectionSummary(route, drag.anchorIndex, routeIndex)
            : null
        drag.range = nextRange
          ? {
              ...nextRange,
              button: null,
              kind: null,
              id: null,
              label: triText(presentation.locale, 'selection'),
            }
          : null
        act.classList.toggle('tri-act--selecting', drag.range != null)
        if (drag.range) rangeController?.preview(drag.range)
        else rangeController?.restore()
      }
      for (const linked of resolved) {
        const linkedIndex = activityScrubElapsedIndexAt(linked.samples, sample.elapsedS)
        const linkedSample = linked.samples[linkedIndex]
        const domain = analysisDomainFromChart(linked.svgEl) ?? {
          startDistanceKm: 0,
          endDistanceKm: linked.samples.at(-1)?.d || 1,
        }
        const x = activityScrubCursorX(linkedSample, domain).toFixed(2)
        linked.cursor.setAttribute('x1', x)
        linked.cursor.setAttribute('x2', x)
        if (linked.svgEl.getAttribute('role') === 'slider') {
          linked.svgEl.setAttribute('aria-valuenow', String(linkedSample.elapsedS))
          linked.svgEl.setAttribute('aria-valuetext', linked.fmt(linkedIndex))
        }
        if (rangeController?.hasLocked() || drag?.range || linked === surf)
          setText(linked.readout, linked.fmt(linkedIndex))
      }
      if (runWalkCursor && runWalkDomain) {
        const x = activityScrubCursorX(sample, runWalkDomain).toFixed(4)
        runWalkCursor.setAttribute('x1', x)
        runWalkCursor.setAttribute('x2', x)
      }
      const cursor = routePoint && drawing?.pointAt(routePoint.d)
      if (marker && cursor) {
        marker.setAttribute('cx', cursor.x)
        marker.setAttribute('cy', cursor.y)
      }
      const linkedReadouts = Boolean(rangeController?.hasLocked() || drag?.range)
      act.classList.add('tri-act--scrub')
      for (const linked of resolved)
        linked.wrap.classList.toggle('tri-elev-wrap--read', linkedReadouts || linked === surf)
    }
    const onMove = (event: PointerEvent) => {
      if (drag && event.pointerId !== drag.pointerId) return
      pendingX = event.clientX
      if (frame != null) return
      frame = window.requestAnimationFrame(() => {
        frame = null
        if (pendingX == null || !surf.svgEl.isConnected) return
        show(pendingX)
        pendingX = null
      })
    }
    const finishFrame = (clientX: number): void => {
      if (frame != null) window.cancelAnimationFrame(frame)
      frame = null
      pendingX = clientX
      show(clientX)
      pendingX = null
    }
    const onDown = (event: PointerEvent): void => {
      if (!event.isPrimary || event.button !== 0 || drag || route.length < 2) return
      const sample = surf.samples[indexAt(event.clientX, surf)]
      pendingX = event.clientX
      drag = {
        pointerId: event.pointerId,
        startClientX: event.clientX,
        anchorIndex: activityScrubElapsedIndexAt(route, sample.elapsedS),
        range: null,
      }
      surf.svgEl.setPointerCapture(event.pointerId)
    }
    const onUp = (event: PointerEvent): void => {
      if (!drag || event.pointerId !== drag.pointerId) return
      finishFrame(event.clientX)
      const selected = drag.range
      const pointerId = drag.pointerId
      drag = null
      act.classList.remove('tri-act--selecting')
      if (selected) rangeController?.lock(selected)
      else if (rangeController?.hasLocked()) rangeController.clear()
      if (surf.svgEl.hasPointerCapture(pointerId)) surf.svgEl.releasePointerCapture(pointerId)
    }
    const onCancel = (event: PointerEvent): void => {
      if (!drag || event.pointerId !== drag.pointerId) return
      drag = null
      rangeController?.restore()
      act.classList.remove('tri-act--selecting')
      onLeave()
    }
    const onLeave = () => {
      if (drag) return
      if (frame != null) window.cancelAnimationFrame(frame)
      frame = null
      pendingX = null
      act.classList.remove('tri-act--scrub')
      for (const r of resolved) r.wrap.classList.remove('tri-elev-wrap--read')
    }
    const showKeyboardSample = (index: number): void => {
      if (frame != null) window.cancelAnimationFrame(frame)
      frame = null
      pendingX = null
      const rect = surf.svgEl.getBoundingClientRect()
      const domain = analysisDomainFromChart(surf.svgEl) ?? {
        startElapsedS: surf.samples[0].elapsedS,
        endElapsedS: surf.samples[surf.samples.length - 1].elapsedS,
      }
      const fraction = activityScrubCursorX(surf.samples[index], domain) / 100
      show(rect.left + fraction * rect.width, index)
    }
    const onKey = (event: KeyboardEvent): void => {
      if (
        surf.svgEl.getAttribute('role') !== 'slider' ||
        event.altKey ||
        event.ctrlKey ||
        event.metaKey
      )
        return
      const elapsedS = Number(surf.svgEl.getAttribute('aria-valuenow'))
      const index = activityScrubKeyboardIndex(surf.samples, elapsedS, event.key)
      if (index == null) return
      event.preventDefault()
      event.stopPropagation()
      showKeyboardSample(index)
    }
    const onFocus = (): void => {
      if (surf.svgEl.getAttribute('role') !== 'slider') return
      showKeyboardSample(
        activityScrubElapsedIndexAt(surf.samples, Number(surf.svgEl.getAttribute('aria-valuenow'))),
      )
    }
    surf.svgEl.addEventListener('pointerdown', onDown, { signal: listeners.signal })
    surf.svgEl.addEventListener('pointermove', onMove, { signal: listeners.signal })
    surf.svgEl.addEventListener('pointerup', onUp, { signal: listeners.signal })
    surf.svgEl.addEventListener('pointerleave', onLeave, { signal: listeners.signal })
    surf.svgEl.addEventListener('pointercancel', onCancel, { signal: listeners.signal })
    surf.svgEl.addEventListener('keydown', onKey, { signal: listeners.signal })
    surf.svgEl.addEventListener('focus', onFocus, { signal: listeners.signal })
    surf.svgEl.addEventListener('blur', onLeave, { signal: listeners.signal })
  }
  const base: ActivityAnalysisController = rangeController ?? {
    preview: () => {},
    restore: () => {},
    lock: () => {},
    clear: () => {},
    hasLocked: () => false,
    dispose: () => {},
  }
  return {
    preview: base.preview,
    restore: base.restore,
    lock: base.lock,
    clear: base.clear,
    hasLocked: base.hasLocked,
    dispose: () => {
      listeners.abort()
      for (const cleanup of frameCleanups) cleanup()
      for (const surface of resolved) surface.readout.remove()
      base.dispose()
    },
  }
}
