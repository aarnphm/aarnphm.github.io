import {
  isSiteAnalyticsHost,
  isSiteAnalyticsPeriod,
  SITE_ANALYTICS_HOSTS,
  SITE_ANALYTICS_IGNORE_KEY,
  SITE_ANALYTICS_STATS_PATH,
  type SiteAnalyticsHost,
  type SiteAnalyticsLists,
  type SiteAnalyticsPeriod,
  type SiteAnalyticsPoint,
  type SiteAnalyticsStats,
} from '../../util/site-analytics'
import { buildSelect } from '../controls/select'
import { Toast, type ToastHandle } from '../scripts/toast'
import { bucketLabel, buildChart } from './chart'
import { fullCount, html } from './dom'
import { buildPanels } from './panels'

/** The /stats dashboard, mounted in the shell that worker/site-analytics/page.ts serves. */

const READ_KEY = 'site-analytics:read-key'

const PERIOD_LABELS: Record<SiteAnalyticsPeriod, string> = {
  '24h': 'last 24 hours',
  '7d': 'last 7 days',
  '30d': 'last 30 days',
  '90d': 'last 90 days',
  '12mo': 'last 12 months',
  all: 'all time',
}

const params = new URLSearchParams(location.search)
const linkedPeriod = params.get('period')
const linkedHost = params.get('host') ?? ''
const state: { period: SiteAnalyticsPeriod; host: SiteAnalyticsHost | '' } = {
  period: isSiteAnalyticsPeriod(linkedPeriod) ? linkedPeriod : '30d',
  host: isSiteAnalyticsHost(linkedHost) ? linkedHost : '',
}

const hosts = buildSelect<SiteAnalyticsHost | ''>({
  id: 'stats-host',
  label: 'host',
  className: 'stats-host',
  groups: [
    {
      options: [
        { value: '', label: 'all hosts' },
        ...SITE_ANALYTICS_HOSTS.map(host => ({ value: host, label: host })),
      ],
    },
  ],
  selected: state.host,
  onSelect: host => choose({ host }),
})
const periods = buildSelect<SiteAnalyticsPeriod>({
  id: 'stats-period',
  label: 'period',
  className: 'stats-period',
  groups: [
    {
      options: (Object.keys(PERIOD_LABELS) as SiteAnalyticsPeriod[]).map(value => ({
        value,
        label: PERIOD_LABELS[value],
      })),
    },
  ],
  selected: state.period,
  onSelect: period => choose({ period }),
})

const totals = html('dl', { class: 'stats-totals' })
const chart = buildChart(point => select(point))
const panels = buildPanels()
const foot = html('p', { class: 'stats-foot' })
const body = html('div', { class: 'stats-body' }, totals, chart.element, panels.element, foot)
body.hidden = true

const keyInput = html('input', {
  type: 'password',
  autocomplete: 'current-password',
  placeholder: 'read key',
  'aria-label': 'read key',
})
const loginNote = html('span', { role: 'status' })
const login = html(
  'form',
  { class: 'stats-login' },
  keyInput,
  html('button', { type: 'submit', class: 'g-button' }, 'open'),
  loginNote,
)
login.hidden = true

function choose(change: Partial<typeof state>) {
  Object.assign(state, change)
  void load()
}

/** The headline numbers, of the whole period or of the bar that is pointed at. */
function renderTotals(
  { period, bucket, totals: whole }: SiteAnalyticsStats,
  point?: SiteAnalyticsPoint,
) {
  const { views, visitors } = point ?? whole
  const when = { hour: 'hour, UTC', day: 'day', week: 'week of', month: 'month' }[bucket]
  const items: [string, string][] = [
    point ? [when, bucketLabel(point.t, bucket)] : ['period', PERIOD_LABELS[period]],
    ['visitors, counted once a day', fullCount(visitors)],
    ['page views', fullCount(views)],
    ['views per visitor', visitors ? (views / visitors).toFixed(2) : fullCount(null)],
    ['here in the last 5 minutes', fullCount(whole.live)],
  ]
  totals.replaceChildren(
    ...items.map(([name, value]) => html('div', {}, html('dt', {}, name), html('dd', {}, value))),
  )
}

/** How long the pointer rests on a bar before its lists are asked for. */
const REST_MS = 120

let stats: SiteAnalyticsStats | null = null
let selected: SiteAnalyticsPoint | undefined
let resting = 0
let shown: SiteAnalyticsLists | null = null
/** Lists of the bars already visited in this period and host. */
let visited = new Map<string, SiteAnalyticsLists>()

function showLists(lists: SiteAnalyticsLists) {
  panels.element.removeAttribute('aria-busy')
  if (shown === lists) return
  shown = lists
  panels.render(lists, stats?.host ?? null)
}

async function readStats<T>(query: URLSearchParams, signal?: AbortSignal): Promise<T | null> {
  const response = await fetch(`${SITE_ANALYTICS_STATS_PATH}?${query}`, {
    headers: { Authorization: `Bearer ${localStorage.getItem(READ_KEY)}` },
    signal,
  })
  if (response.status === 401) {
    askForKey('that key did not work')
    return null
  }
  const result = (await response.json()) as T | { error: string }
  if (result && typeof result === 'object' && 'error' in result) throw new Error(result.error)
  return result as T
}

function statsQuery(at?: string): URLSearchParams {
  const query = new URLSearchParams({ period: state.period })
  if (state.host) query.set('host', state.host)
  if (at) query.set('at', at)
  return query
}

/** The numbers follow the pointer at once; the lists follow when it rests on a bar. */
function select(point?: SiteAnalyticsPoint) {
  if (!stats) return
  selected = point
  window.clearTimeout(resting)
  renderTotals(stats, point)
  if (!point) return showLists(stats)
  const known = visited.get(point.t)
  if (known) return showLists(known)
  panels.element.setAttribute('aria-busy', 'true')
  resting = window.setTimeout(() => void loadLists(point), REST_MS)
}

async function loadLists(point: SiteAnalyticsPoint) {
  const cache = visited
  try {
    const lists = await readStats<SiteAnalyticsLists>(statsQuery(point.t))
    if (!lists) return
    if (stats?.host) lists.hosts = [{ key: stats.host, ...point }]
    cache.set(point.t, lists)
    if (selected === point) showLists(lists)
  } catch (error) {
    if (selected === point) report(error)
  }
}

function report(error: unknown) {
  toasts.show(error instanceof Error ? error.message : 'stats are unavailable', {
    durationMs: body.hidden ? 0 : 6000,
  })
}

function renderFoot() {
  const ignored = localStorage.getItem(SITE_ANALYTICS_IGNORE_KEY) === '1'
  const toggle = html(
    'button',
    { type: 'button', class: 'g-button' },
    ignored ? 'count them' : 'stop counting them',
  )
  toggle.addEventListener('click', () => {
    if (ignored) localStorage.removeItem(SITE_ANALYTICS_IGNORE_KEY)
    else localStorage.setItem(SITE_ANALYTICS_IGNORE_KEY, '1')
    renderFoot()
  })
  foot.replaceChildren(
    `visits from this browser on ${location.hostname} are ${ignored ? 'not ' : ''}counted`,
    toggle,
  )
}

function askForKey(note: string) {
  localStorage.removeItem(READ_KEY)
  body.hidden = true
  login.hidden = false
  loginNote.textContent = note
  keyInput.focus()
}

const toasts = new Toast()
let loading: { request: AbortController; toast: ToastHandle } | null = null

async function load() {
  const query = statsQuery()
  history.replaceState(null, '', `?${query}`)
  if (!localStorage.getItem(READ_KEY)) return askForKey('')

  loading?.request.abort()
  loading?.toast.dismiss()
  const current = {
    request: new AbortController(),
    toast: toasts.show(`loading ${PERIOD_LABELS[state.period]}…`, { durationMs: 0 }),
  }
  loading = current
  body.setAttribute('aria-busy', 'true')
  try {
    const result = await readStats<SiteAnalyticsStats>(query, current.request.signal)
    if (!result) return
    stats = result
    visited = new Map()
    login.hidden = true
    body.hidden = false
    chart.render(result)
    select()
  } catch (error) {
    // The last numbers stay on screen; the toast says why they did not change.
    if (!current.request.signal.aborted) report(error)
  } finally {
    if (loading === current) {
      loading = null
      current.toast.dismiss()
      body.removeAttribute('aria-busy')
    }
  }
}

login.addEventListener('submit', event => {
  event.preventDefault()
  localStorage.setItem(READ_KEY, keyInput.value.trim())
  void load()
})

document
  .getElementById('stats')
  ?.append(
    html(
      'header',
      { class: 'stats-head' },
      html('h1', {}, 'stats'),
      hosts.element,
      periods.element,
    ),
    login,
    body,
  )
hosts.mount()
periods.mount()
renderFoot()
void load()
