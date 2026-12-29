import type { SiteAnalyticsPoint, SiteAnalyticsStats } from '../../util/site-analytics'
import { fullCount, html, shortCount, svg } from './dom'

const PAD = { top: 6, right: 2, bottom: 20, left: 40 }
const LABEL_WIDTH = 84

const bucketLabel = (t: string, bucket: SiteAnalyticsStats['bucket']) =>
  ({ hour: t.slice(11, 16), day: t.slice(5, 10), week: t.slice(0, 10), month: t.slice(0, 7) })[
    bucket
  ]

/** Page views as bars and visitors as a line over them; pointing at a bucket reads it out below. */
export function buildChart(): {
  element: HTMLElement
  render: (stats: SiteAnalyticsStats) => void
} {
  const plot = svg('svg', { role: 'img', 'aria-label': 'page views and visitors over time' })
  const caption = html('figcaption')
  const element = html('figure', { class: 'stats-chart' }, plot, caption)
  let stats: SiteAnalyticsStats | null = null
  let hovered = -1

  const readOut = (point?: SiteAnalyticsPoint) => {
    const views = html('span', { class: 'key' }, 'page views')
    const visitors = html('span', { class: 'key visitors' }, 'visitors')
    if (!stats || !point) return caption.replaceChildren(views, visitors)
    const { bucket } = stats
    const label = bucketLabel(point.t, bucket)
    views.append(` ${fullCount(point.views)}`)
    visitors.append(` ${fullCount(point.visitors)}`)
    const when = { hour: `${label} UTC`, day: label, week: `week of ${label}`, month: label }
    caption.replaceChildren(views, visitors, html('span', {}, when[bucket]))
  }

  const layout = () => {
    const { width, height } = plot.getBoundingClientRect()
    const count = Math.max(1, stats?.series.length ?? 0)
    return { width, height, count, step: (width - PAD.left - PAD.right) / count }
  }

  const draw = () => {
    plot.replaceChildren()
    hovered = -1
    readOut()
    const { width, height, count, step } = layout()
    if (!stats || !width || !height) return
    const { series, bucket } = stats
    const floor = height - PAD.bottom
    const max = Math.max(1, ...series.map(point => Math.max(point.views, point.visitors ?? 0)))
    const y = (value: number) => floor - (value / max) * (floor - PAD.top)
    const x = (index: number) => PAD.left + index * step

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
    plot.append(
      svg('path', { d: path }),
      svg('line', { x1: PAD.left, x2: width - PAD.right, y1: floor, y2: floor }),
      svg('text', { x: PAD.left - 6, y: PAD.top + 9, 'text-anchor': 'end' }, shortCount(max)),
      svg('text', { x: PAD.left - 6, y: floor, 'text-anchor': 'end' }, '0'),
    )
    const every = Math.max(1, Math.ceil(LABEL_WIDTH / step))
    for (let index = 0; index < count && series[index]; index += every) {
      if (x(index) + LABEL_WIDTH > width && index > 0) break
      plot.append(svg('text', { x: x(index), y: height - 4 }, bucketLabel(series[index].t, bucket)))
    }
  }

  plot.addEventListener('pointermove', event => {
    const { height, step } = layout()
    const index = Math.floor((event.clientX - plot.getBoundingClientRect().left - PAD.left) / step)
    if (index === hovered) return
    hovered = index
    plot.querySelector('.hover')?.remove()
    const point = stats?.series[index]
    readOut(point)
    if (!point) return
    plot.prepend(
      svg('rect', {
        class: 'hover',
        x: PAD.left + index * step,
        y: 0,
        width: step,
        height: height - PAD.bottom,
      }),
    )
  })
  plot.addEventListener('pointerleave', () => {
    hovered = -1
    plot.querySelector('.hover')?.remove()
    readOut()
  })
  new ResizeObserver(draw).observe(plot)

  return {
    element,
    render(next) {
      stats = next
      draw()
    },
  }
}
