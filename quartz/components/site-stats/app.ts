import {
  isSiteAnalyticsHost,
  isSiteAnalyticsPeriod,
  SITE_ANALYTICS_HOSTS,
  SITE_ANALYTICS_IGNORE_KEY,
  SITE_ANALYTICS_STATS_PATH,
  type SiteAnalyticsHost,
  type SiteAnalyticsPeriod,
  type SiteAnalyticsStats,
} from '../../util/site-analytics'
import { buildSelect } from '../controls/select'
import { Toast, type ToastHandle } from '../scripts/toast'
import { buildChart } from './chart'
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
const chart = buildChart()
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

function renderTotals({ totals: { views, visitors, live } }: SiteAnalyticsStats) {
  const items: [string, string][] = [
    ['visitors, counted once a day', fullCount(visitors)],
    ['page views', fullCount(views)],
    ['views per visitor', visitors ? (views / visitors).toFixed(2) : fullCount(null)],
    ['here in the last 5 minutes', fullCount(live)],
  ]
  totals.replaceChildren(
    ...items.map(([name, value]) => html('div', {}, html('dt', {}, name), html('dd', {}, value))),
  )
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
  const query = new URLSearchParams({ period: state.period })
  if (state.host) query.set('host', state.host)
  history.replaceState(null, '', `?${query}`)
  const key = localStorage.getItem(READ_KEY)
  if (!key) return askForKey('')

  loading?.request.abort()
  loading?.toast.dismiss()
  const current = {
    request: new AbortController(),
    toast: toasts.show(`loading ${PERIOD_LABELS[state.period]}…`, { durationMs: 0 }),
  }
  loading = current
  body.setAttribute('aria-busy', 'true')
  try {
    const response = await fetch(`${SITE_ANALYTICS_STATS_PATH}?${query}`, {
      headers: { Authorization: `Bearer ${key}` },
      signal: current.request.signal,
    })
    if (response.status === 401) return askForKey('that key did not work')
    const result = (await response.json()) as SiteAnalyticsStats | { error: string }
    if ('error' in result) throw new Error(result.error)
    login.hidden = true
    body.hidden = false
    renderTotals(result)
    panels.render(result)
    chart.render(result)
  } catch (error) {
    if (current.request.signal.aborted) return
    // The last numbers stay on screen; the toast says why they did not change.
    toasts.show(error instanceof Error ? error.message : 'stats are unavailable', {
      durationMs: body.hidden ? 0 : 6000,
    })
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
