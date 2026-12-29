import {
  SITE_ANALYTICS_HOSTS,
  type SiteAnalyticsBreakdown,
  type SiteAnalyticsHost,
  type SiteAnalyticsLists,
  type SiteAnalyticsRow,
} from '../../util/site-analytics'
import { fullCount, html, shortCount } from './dom'

/** In reading order: the four lists with long labels share the first row, the rest the second. */
const PANELS: [SiteAnalyticsBreakdown, string][] = [
  ['pages', 'pages'],
  ['sources', 'sources'],
  ['outbound', 'outbound links'],
  ['notFound', 'not found'],
  ['countries', 'countries'],
  ['devices', 'devices'],
  ['browsers', 'browsers'],
  ['os', 'systems'],
  ['hosts', 'hosts'],
]

const regions = new Intl.DisplayNames(['en'], { type: 'region' })

function country(code: string): string {
  if (!code || code === 'XX') return 'unknown'
  try {
    return regions.of(code) ?? code
  } catch {
    return code
  }
}

function rowLabel(report: SiteAnalyticsBreakdown, key: string): string {
  if (report === 'sources' && !key) return 'direct'
  if (report === 'countries') return country(key)
  if (report === 'outbound') return key.replace(/^https?:\/\/(www\.)?/, '').replace(/\/$/, '')
  return key || 'unknown'
}

function rowHref(report: SiteAnalyticsBreakdown, key: string, host: string): string | null {
  if (report === 'outbound' && /^https?:\/\//.test(key)) return key
  return report === 'pages' && key.startsWith('/') ? `https://${host}${key}` : null
}

function table(
  report: SiteAnalyticsBreakdown,
  title: string,
  rows: SiteAnalyticsRow[],
  host: string,
): HTMLTableElement {
  // Bars follow visitors, the sort order; hosts have no visitor count before the switch.
  const size = (row: SiteAnalyticsRow) =>
    report === 'hosts' ? row.views : (row.visitors ?? row.views)
  const max = Math.max(1, ...rows.map(size))
  const count = (value: number | null) => html('td', { title: fullCount(value) }, shortCount(value))
  const body = rows.map(row => {
    const text = rowLabel(report, row.key)
    const href = rowHref(report, row.key, host)
    const label = html(
      'td',
      { title: text },
      href ? html('a', { href, rel: 'noreferrer noopener', target: '_blank' }, text) : text,
    )
    label.style.setProperty('--share', `${((size(row) / max) * 100).toFixed(1)}%`)
    return html('tr', {}, label, count(row.visitors), count(row.views))
  })
  const heads = [title, 'visitors', 'views'].map(name => html('th', { scope: 'col' }, name))
  return html('table', {}, html('thead', {}, html('tr', {}, ...heads)), html('tbody', {}, ...body))
}

export function buildPanels(): {
  element: HTMLElement
  render: (lists: SiteAnalyticsLists, host: SiteAnalyticsHost | null) => void
} {
  const element = html('div', { class: 'stats-panels' })
  return {
    element,
    render(lists, host) {
      element.replaceChildren(
        ...PANELS.map(([report, title]) => {
          const rows = lists[report]
          const scroll = html(
            'div',
            { class: 'stats-scroll', tabindex: 0, role: 'region', 'aria-label': title },
            table(report, title, rows, host ?? SITE_ANALYTICS_HOSTS[0]),
          )
          if (!rows.length)
            scroll.append(html('p', { class: 'stats-empty' }, 'none in this period'))
          return html('div', { class: 'stats-panel' }, scroll)
        }),
      )
    },
  }
}
