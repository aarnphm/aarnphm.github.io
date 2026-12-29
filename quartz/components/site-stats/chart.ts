import type { SiteAnalyticsPoint, SiteAnalyticsStats } from '../../util/site-analytics'
import { html, shortCount, svg } from './dom'

const PAD = { top: 6, right: 2, bottom: 20, left: 40 }
const LABEL_WIDTH = 84
const LEVEL_HEIGHT = 80

export const bucketLabel = (t: string, bucket: SiteAnalyticsStats['bucket']) =>
  ({ hour: t.slice(11, 16), day: t, week: t, month: t.slice(0, 7) })[bucket]

/** A round step, 1, 2 or 5 times a power of ten, for about `count` levels up to `max`. */
function levelStep(max: number, count: number): number {
  const rough = Math.max(1, max / Math.max(1, count))
  const power = 10 ** Math.floor(Math.log10(rough))
  const steps = [1, 2, 5, 10].map(factor => factor * power).filter(step => step <= max)
  return steps.find(step => step >= rough) ?? steps.at(-1) ?? max
}

/**
 * Page views as bars and visitors as a line over them. `onSelect` gets the bar under the pointer,
 * else the one a click or the arrow keys pinned, else nothing.
 */
export function buildChart(onSelect: (point?: SiteAnalyticsPoint) => void): {
  element: HTMLElement
  render: (stats: SiteAnalyticsStats) => void
} {
  const plot = svg('svg', {
    tabindex: 0,
    role: 'slider',
    'aria-label': 'bar of the chart',
    'aria-valuemin': 0,
  })
  const highlight = svg('rect', { class: 'hover', y: 0 })
  const hint = html('span')
  const element = html(
    'figure',
    { class: 'stats-chart' },
    plot,
    html(
      'figcaption',
      {},
      html('span', { class: 'key' }, 'page views'),
      html('span', { class: 'key visitors' }, 'visitors'),
      hint,
    ),
  )
  let stats: SiteAnalyticsStats | null = null
  let hovered = -1
  let pinned = -1
  let active = -1

  const layout = () => {
    const { left, width, height } = plot.getBoundingClientRect()
    const count = Math.max(1, stats?.series.length ?? 0)
    return { left, width, height, step: (width - PAD.left - PAD.right) / count }
  }

  const mark = () => {
    const { height, step } = layout()
    const point = stats?.series[active]
    highlight.setAttribute('visibility', point ? 'visible' : 'hidden')
    plot.classList.toggle('picking', Boolean(point))
    plot.querySelector('.picked')?.classList.remove('picked')
    plot.querySelectorAll('.views')[active]?.classList.add('picked')
    highlight.setAttribute('x', String(PAD.left + Math.max(0, active) * step))
    highlight.setAttribute('width', String(Math.max(0, step)))
    highlight.setAttribute('height', String(Math.max(0, height - PAD.bottom)))
    hint.textContent = pinned < 0 ? 'click a bar to keep it' : 'click it again to go back'
    plot.setAttribute('aria-valuemax', String(Math.max(0, (stats?.series.length ?? 0) - 1)))
    plot.setAttribute('aria-valuenow', String(Math.max(0, active)))
    plot.setAttribute(
      'aria-valuetext',
      stats && point ? bucketLabel(point.t, stats.bucket) : 'whole period',
    )
  }

  const update = () => {
    const next = hovered < 0 ? pinned : hovered
    if (next !== active) {
      active = next
      onSelect(stats?.series[active])
    }
    mark()
  }

  const draw = () => {
    plot.replaceChildren(highlight)
    const { width, height, step } = layout()
    if (!stats || !width || !height) return mark()
    const { series, bucket } = stats
    const floor = height - PAD.bottom
    const max = Math.max(1, ...series.map(point => Math.max(point.views, point.visitors ?? 0)))
    const y = (value: number) => floor - (value / max) * (floor - PAD.top)
    const x = (index: number) => PAD.left + index * step

    const level = levelStep(max, Math.floor((floor - PAD.top) / LEVEL_HEIGHT))
    for (let value = 0; value <= max; value += level) {
      plot.append(
        svg('line', {
          class: value ? 'level' : 'floor',
          x1: PAD.left,
          x2: width - PAD.right,
          y1: y(value),
          y2: y(value),
        }),
        svg(
          'text',
          { x: PAD.left - 6, y: Math.max(10, y(value) + 4), 'text-anchor': 'end' },
          shortCount(value),
        ),
      )
    }

    let path = ''
    series.forEach(({ views, visitors }, index) => {
      const gap = Math.min(2, step * 0.2)
      plot.append(
        svg('rect', {
          class: 'views',
          x: x(index) + gap / 2,
          y: y(views),
          width: step - gap,
          height: floor - y(views),
        }),
      )
      // A bucket with no visitor count breaks the line.
      if (visitors === null) return
      const joined = index > 0 && series[index - 1].visitors !== null
      path += `${joined ? 'L' : 'M'}${(x(index) + step / 2).toFixed(1)} ${y(visitors).toFixed(1)}`
    })
    plot.append(svg('path', { d: path }))
    const every = Math.max(1, Math.ceil(LABEL_WIDTH / step))
    for (let index = 0; index < series.length; index += every) {
      if (x(index) + LABEL_WIDTH > width && index > 0) break
      plot.append(svg('text', { x: x(index), y: height - 4 }, bucketLabel(series[index].t, bucket)))
    }
    mark()
  }

  const barAt = (event: MouseEvent) => {
    const { left, step } = layout()
    const index = Math.floor((event.clientX - left - PAD.left) / step)
    return stats?.series[index] ? index : -1
  }

  plot.addEventListener('pointermove', event => {
    hovered = barAt(event)
    update()
  })
  for (const type of ['pointerleave', 'pointercancel'] as const) {
    plot.addEventListener(type, () => {
      hovered = -1
      update()
    })
  }
  plot.addEventListener('click', event => {
    const index = barAt(event)
    pinned = index === pinned ? -1 : index
    update()
  })
  plot.addEventListener('keydown', event => {
    const last = (stats?.series.length ?? 0) - 1
    const next = {
      ArrowLeft: pinned < 0 ? last : Math.max(0, pinned - 1),
      ArrowRight: pinned < 0 ? 0 : Math.min(last, pinned + 1),
      Home: 0,
      End: last,
      Escape: -1,
    }[event.key]
    if (next === undefined) return
    event.preventDefault()
    pinned = next
    update()
  })
  new ResizeObserver(draw).observe(plot)

  return {
    element,
    render(next) {
      stats = next
      hovered = pinned = active = -1
      draw()
    },
  }
}
