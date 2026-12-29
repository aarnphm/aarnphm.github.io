import { SITE_ANALYTICS_IGNORE_KEY } from '../quartz/util/site-analytics'

/**
 * The /stats dashboard: one self-contained page, no site bundle, inline style and script under a
 * per-response CSP nonce. Every value from the stats API is set with textContent, since paths,
 * sources and outbound urls are visitor-controlled text.
 */
export function siteAnalyticsPageHtml(nonce: string, hosts: readonly string[]): string {
  const config = JSON.stringify({ hosts, ignoreKey: SITE_ANALYTICS_IGNORE_KEY }).replace(
    /</g,
    '\\u003c',
  )
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>stats · aarnphm.xyz</title>
<style nonce="${nonce}">
:root {
  color-scheme: light dark;
  --paper: #fffcf0; --ink: #100f0f; --muted: #6f6e69; --rule: #e6e4d9;
  --views: #cdd597; --visitors: #fdb2a2; --bar: color-mix(in srgb, var(--views) 45%, transparent);
  --serif: Cambria, "Iowan Old Style", "Palatino Linotype", Georgia, serif;
  --mono: "Berkeley Mono", ui-monospace, "SF Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root { --paper: #100f0f; --ink: #cecdc3; --muted: #878580; --rule: #282726;
    --bar: color-mix(in srgb, var(--views) 22%, transparent); }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 15px/1.45 var(--serif); }
main { max-width: 68rem; margin: 0 auto; padding: 2.5rem 1.25rem 4rem; }
header { display: flex; flex-wrap: wrap; gap: .75rem 1.5rem; align-items: baseline; justify-content: space-between;
  border-bottom: 1px solid var(--ink); padding-bottom: .6rem; }
h1 { font-size: 1.35rem; font-weight: 400; margin: 0; letter-spacing: .01em; }
h2 { font-size: .8rem; font-weight: 400; text-transform: lowercase; letter-spacing: .06em; color: var(--muted);
  margin: 0 0 .4rem; font-family: var(--mono); }
.controls { display: flex; gap: .4rem; flex-wrap: wrap; font-family: var(--mono); font-size: .8rem; }
button, select, input { font: inherit; color: inherit; background: transparent; border: 1px solid var(--rule);
  padding: .2rem .55rem; border-radius: 0; cursor: pointer; }
button[aria-pressed="true"] { border-color: var(--ink); background: var(--ink); color: var(--paper); }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr)); gap: 1rem; margin: 1.5rem 0 1rem; }
.kpi b { display: block; font: 400 1.9rem/1.1 var(--mono); font-variant-numeric: tabular-nums; }
.kpi span { font-family: var(--mono); font-size: .75rem; color: var(--muted); }
.kpi.live b::after { content: " ●"; font-size: .7rem; vertical-align: middle; color: var(--visitors); }
figure { margin: 0 0 2rem; }
svg { display: block; width: 100%; height: 12rem; overflow: visible; }
.axis { fill: var(--muted); font: 10px var(--mono); }
.legend { font: .72rem var(--mono); color: var(--muted); display: flex; gap: 1rem; margin-top: .35rem; }
.legend i { display: inline-block; width: .7rem; height: .7rem; margin-right: .3rem; vertical-align: -1px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(19rem, 1fr)); gap: 2rem 2.5rem; }
table { width: 100%; border-collapse: collapse; font-size: .86rem; }
th { font: 400 .7rem var(--mono); color: var(--muted); text-align: right; padding: 0 0 .2rem .6rem; }
th:first-child { text-align: left; padding-left: 0; }
td { padding: .18rem 0 .18rem .6rem; border-top: 1px solid var(--rule); text-align: right;
  font-family: var(--mono); font-size: .78rem; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.label { text-align: left; padding-left: 0; font-family: var(--serif); font-size: .86rem; max-width: 0;
  width: 100%; overflow: hidden; text-overflow: ellipsis;
  background: linear-gradient(to right, var(--bar) var(--w, 0%), transparent var(--w, 0%)); }
td.label a { color: inherit; text-decoration: none; }
td.label a:hover { text-decoration: underline; }
.empty { color: var(--muted); font-style: italic; font-size: .85rem; }
.note { color: var(--muted); font-size: .8rem; font-family: var(--mono); margin-top: 3rem; }
.note button { font-size: .75rem; }
form { margin-top: 3rem; display: flex; gap: .5rem; flex-wrap: wrap; font-family: var(--mono); font-size: .85rem; }
form input { min-width: 16rem; cursor: text; }
[hidden] { display: none !important; }
</style>
</head>
<body>
<main>
<header>
  <h1>aarnphm.xyz · stats</h1>
  <div class="controls" id="controls">
    <span id="periods"></span>
    <select id="host" aria-label="host"></select>
  </div>
</header>
<p id="status" class="empty"></p>
<section id="dashboard" hidden>
  <div class="kpis" id="kpis"></div>
  <figure>
    <svg id="chart" role="img" aria-label="visitors and page views over time"></svg>
    <figcaption class="legend"><span><i id="legend-views"></i>page views</span><span><i id="legend-visitors"></i>unique visitors</span></figcaption>
  </figure>
  <div class="grid" id="tables"></div>
  <p class="note" id="ignore-note"></p>
</section>
<form id="login" hidden>
  <input type="password" id="key" autocomplete="current-password" placeholder="read key" aria-label="read key">
  <button type="submit">open</button>
</form>
</main>
<script nonce="${nonce}">
(() => {
  const config = ${config}
  const KEY = 'site-analytics:read-key'
  const PERIODS = ['24h', '7d', '30d', '90d']
  const TABLES = [
    ['pages', 'pages', 'page'],
    ['sources', 'sources', 'source'],
    ['countries', 'countries', 'country'],
    ['devices', 'devices', 'device'],
    ['browsers', 'browsers', 'browser'],
    ['os', 'operating systems', 'os'],
    ['hosts', 'hosts', 'host'],
    ['outbound', 'outbound links', 'link'],
    ['notFound', 'not found (404)', 'path'],
  ]
  const $ = id => document.getElementById(id)
  const el = (tag, props = {}, ...children) => {
    const node = document.createElement(tag)
    for (const [name, value] of Object.entries(props)) {
      if (name === 'text') node.textContent = value
      else node.setAttribute(name, value)
    }
    for (const child of children) if (child) node.append(child)
    return node
  }
  const svg = (tag, attrs = {}) => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag)
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, String(value))
    return node
  }
  const fmt = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 })
  const full = new Intl.NumberFormat('en')
  const regions = (() => { try { return new Intl.DisplayNames(['en'], { type: 'region' }) } catch { return null } })()
  const params = new URLSearchParams(location.search)
  const state = {
    period: PERIODS.includes(params.get('period')) ? params.get('period') : '30d',
    host: config.hosts.includes(params.get('host')) ? params.get('host') : '',
  }
  const readKey = () => { try { return localStorage.getItem(KEY) || '' } catch { return '' } }

  const periods = $('periods')
  for (const period of PERIODS) {
    const button = el('button', { type: 'button', 'data-period': period, text: period })
    button.addEventListener('click', () => { state.period = period; load() })
    periods.append(button, ' ')
  }
  const hostSelect = $('host')
  hostSelect.append(el('option', { value: '', text: 'all hosts' }))
  for (const host of config.hosts) hostSelect.append(el('option', { value: host, text: host }))
  hostSelect.addEventListener('change', () => { state.host = hostSelect.value; load() })

  $('login').addEventListener('submit', event => {
    event.preventDefault()
    try { localStorage.setItem(KEY, $('key').value.trim()) } catch {}
    load()
  })

  const label = (table, key) => {
    if (table === 'sources' && !key) return 'direct / none'
    if (table === 'countries') return (key && key !== 'XX' && regions?.of(key)) || 'unknown'
    return key || '(none)'
  }
  const href = (table, key) => {
    if (table === 'outbound' && /^https?:\\/\\//.test(key)) return key
    if (table === 'pages' && key.startsWith('/')) return 'https://' + (state.host || config.hosts[0]) + key
    return null
  }

  function renderTable(name, title, column, rows) {
    const max = Math.max(1, ...rows.map(row => row.visitors))
    const body = el('tbody')
    for (const row of rows) {
      const text = label(name, row.key)
      const link = href(name, row.key)
      const cell = el('td', { class: 'label', title: text },
        link ? el('a', { href: link, rel: 'noreferrer noopener', target: '_blank', text }) : document.createTextNode(text))
      cell.style.setProperty('--w', ((row.visitors / max) * 100).toFixed(1) + '%')
      body.append(el('tr', {}, cell,
        el('td', { text: fmt.format(row.visitors), title: full.format(row.visitors) }),
        el('td', { text: fmt.format(row.views), title: full.format(row.views) })))
    }
    const head = el('thead', {}, el('tr', {}, el('th', { text: column }), el('th', { text: 'visitors' }), el('th', { text: 'views' })))
    return el('section', {}, el('h2', { text: title }),
      rows.length ? el('table', {}, head, body) : el('p', { class: 'empty', text: 'nothing yet' }))
  }

  function renderChart(series) {
    const chart = $('chart')
    chart.replaceChildren()
    const width = chart.clientWidth || 800
    const height = chart.clientHeight || 192
    chart.setAttribute('viewBox', '0 0 ' + width + ' ' + height)
    const pad = { top: 8, right: 4, bottom: 18, left: 34 }
    const innerW = width - pad.left - pad.right
    const innerH = height - pad.top - pad.bottom
    const max = Math.max(1, ...series.map(point => point.views))
    const y = value => pad.top + innerH - (value / max) * innerH
    const step = innerW / Math.max(1, series.length)
    series.forEach((point, index) => {
      const bar = svg('rect', { x: pad.left + index * step + step * 0.12, y: y(point.views),
        width: Math.max(1, step * 0.76), height: pad.top + innerH - y(point.views), fill: 'var(--views)' })
      bar.append(svg('title'))
      bar.firstChild.textContent = point.t + ' · ' + full.format(point.views) + ' views · ' + full.format(point.visitors) + ' visitors'
      chart.append(bar)
    })
    if (series.length) {
      chart.append(svg('polyline', { fill: 'none', stroke: 'var(--visitors)', 'stroke-width': 2, 'stroke-linejoin': 'round',
        points: series.map((point, index) => (pad.left + (index + 0.5) * step).toFixed(1) + ',' + y(point.visitors).toFixed(1)).join(' ') }))
    }
    chart.append(svg('line', { x1: pad.left, x2: width - pad.right, y1: pad.top + innerH, y2: pad.top + innerH, stroke: 'var(--rule)' }))
    const tick = (text, attrs) => { const node = svg('text', { class: 'axis', ...attrs }); node.textContent = text; chart.append(node) }
    tick(fmt.format(max), { x: pad.left - 6, y: pad.top + 8, 'text-anchor': 'end' })
    tick('0', { x: pad.left - 6, y: pad.top + innerH, 'text-anchor': 'end' })
    const day = t => state.period === '24h' ? t.slice(11, 16) : t.slice(5, 10)
    if (series.length) {
      tick(day(series[0].t), { x: pad.left, y: height - 4 })
      tick(day(series[series.length - 1].t), { x: width - pad.right, y: height - 4, 'text-anchor': 'end' })
    }
    $('legend-views').style.background = 'var(--views)'
    $('legend-visitors').style.background = 'var(--visitors)'
  }

  function renderIgnore() {
    const note = $('ignore-note')
    let ignored = false
    try { ignored = localStorage.getItem(config.ignoreKey) === '1' } catch {}
    const button = el('button', { type: 'button', text: ignored ? 'count them' : 'stop counting them' })
    button.addEventListener('click', () => {
      try { ignored ? localStorage.removeItem(config.ignoreKey) : localStorage.setItem(config.ignoreKey, '1') } catch {}
      renderIgnore()
    })
    note.replaceChildren(
      document.createTextNode('visits from this browser on ' + location.hostname + (ignored ? ' are not counted. ' : ' are counted. ')),
      button)
  }

  let pending = null
  async function load() {
    for (const button of periods.querySelectorAll('button')) button.setAttribute('aria-pressed', String(button.dataset.period === state.period))
    hostSelect.value = state.host
    const query = new URLSearchParams({ period: state.period })
    if (state.host) query.set('host', state.host)
    history.replaceState(null, '', '?' + query)
    const key = readKey()
    if (!key) { $('login').hidden = false; $('status').textContent = ''; return }
    pending?.abort()
    pending = new AbortController()
    $('status').textContent = 'loading…'
    let response
    try {
      response = await fetch('/api/stats?' + query, { headers: { Authorization: 'Bearer ' + key }, signal: pending.signal })
    } catch (error) {
      if (error.name !== 'AbortError') $('status').textContent = 'network error'
      return
    }
    const data = await response.json().catch(() => ({}))
    if (response.status === 401) {
      try { localStorage.removeItem(KEY) } catch {}
      $('login').hidden = false
      $('dashboard').hidden = true
      $('status').textContent = 'that key did not work'
      return
    }
    if (!response.ok) { $('status').textContent = data.error || 'stats unavailable (' + response.status + ')'; return }
    $('login').hidden = true
    $('status').textContent = ''
    $('dashboard').hidden = false
    const { totals } = data
    const kpi = (value, text, extra) => el('div', { class: 'kpi' + (extra ? ' ' + extra : '') },
      el('b', { text: value }), el('span', { text }))
    $('kpis').replaceChildren(
      kpi(full.format(totals.visitors), 'unique visitors'),
      kpi(full.format(totals.views), 'page views'),
      kpi(totals.visitors ? (totals.views / totals.visitors).toFixed(2) : '0', 'views per visitor'),
      kpi(full.format(totals.live), 'in the last 5 minutes', 'live'))
    renderChart(data.series || [])
    $('tables').replaceChildren(...TABLES.map(([name, title, column]) => renderTable(name, title, column, data[name] || [])))
    renderIgnore()
  }

  load()
})()
</script>
</body>
</html>`
}
