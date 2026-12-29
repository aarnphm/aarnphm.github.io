import assert from 'node:assert/strict'
import { mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { after, before, test } from 'node:test'
import { createTestHarness } from 'wrangler'
import {
  ALL_DAYS,
  historySql,
  plausibleHistory,
} from '../quartz/scripts/site-analytics-history/plausible'
import {
  shiftDay,
  SITE_ANALYTICS_BREAKDOWNS,
  type SiteAnalyticsLists,
  type SiteAnalyticsStats,
} from '../quartz/util/site-analytics'

/**
 * Drives /stats and the nightly rollup in workerd over a real local D1: synthetic Plausible exports
 * go through the importer, and a stand-in for the Analytics Engine SQL API filters and groups the
 * events below as the queries ask.
 */

const origin = 'https://aarnphm.xyz'
const today = new Date().toISOString().slice(0, 10)
const ago = (days: number) => shiftDay(today, -days)
const SWITCH = ago(3)

const reports = (days: string[], hosts: string[]) => {
  const each = (row: (day: string, host: string) => string) =>
    days.flatMap(day => hosts.map(host => row(day, host))).join('\n')
  const perDay = (row: (day: string) => string) => days.map(row).join('\n')
  const n = hosts.length
  return {
    visitors: `"date","visitors","pageviews"\n${perDay(day => `${day},${n},${2 * n}`)}`,
    pages: `"date","hostname","page","visits","visitors","pageviews"\n${each((day, host) => `${day},"${host}","/a ""b"", c/",1,1,2`)}`,
    sources: `"date","source","referrer","utm_source","pageviews","visitors"\n${perDay(day => `${day},"Google","www.google.com/","",${2 * n},${n}`)}`,
    locations: `"date","country","region","city","visitors","pageviews"\n${perDay(day => `${day},"CA","","",${n},${2 * n}`)}`,
    devices: `"date","device","visitors","pageviews"\n${perDay(day => `${day},"Laptop",${n},${2 * n}`)}`,
    browsers: `"date","browser","browser_version","visitors","pageviews"\n${perDay(day => `${day},"Microsoft Edge","1",${n},${2 * n}`)}`,
    operating_systems: `"date","operating_system","operating_system_version","visitors","pageviews"\n${perDay(day => `${day},"Mac","15",${n},${2 * n}`)}`,
    custom_events: `"date","name","link_url","path","visitors","events"\n${perDay(day => `${day},"Outbound Link: Click","https://example.com/x?y=1","",1,1`)}`,
    custom_props: `"date","property","value","visitors","events"\n${perDay(day => `${day},"path","/gone/",1,1`)}`,
  } as Record<string, string>
}
const exported = (name: string, days: string[], hosts: string[]) => {
  const csv = reports(days, hosts)
  return { name, read: (report: string) => csv[report] }
}

const APEX = 'aarnphm.xyz'
const NOTES = 'notes.aarnphm.xyz'
const history = plausibleHistory([
  // The shared site starts five days ago, a partial day, so `all` uses it from four days ago.
  exported('shared', [ago(5), ago(4), SWITCH], [APEX, NOTES]),
  exported('apex', [ago(400), ago(5), ago(4), SWITCH], [APEX]),
])

/** Collector events: one visitor on two hosts a day, from the day of the switch to today. */
const events = [3, 2, 1, 0].flatMap(days =>
  [APEX, NOTES].map(host => ({
    t: `${ago(days)} 00:00:00`,
    index1: host,
    blobs: ['pageview', host, '/new', '', 'CA', 'Laptop', 'Edge', 'macOS', `v${days}`, ''],
  })),
)

let server: ReturnType<typeof createTestHarness> | undefined
let directory: string | undefined

before(async () => {
  directory = await realpath(await mkdtemp(path.join(tmpdir(), 'site-analytics-')))
  const migration = await readFile(
    'migrations/site-analytics/0000_site_analytics_daily.sql',
    'utf8',
  )
  const statements = [
    ...migration.split('--> statement-breakpoint'),
    // Two parts, as on the free plan; the second must leave the first alone.
    ...historySql(history, { ...ALL_DAYS, since: ago(4) }).split(/;\n/),
    ...historySql(history, { ...ALL_DAYS, before: ago(4) }).split(/;\n/),
  ]
    .map(statement => statement.trim())
    .filter(Boolean)
  const main = path.join(directory, 'entry.ts')
  await writeFile(
    main,
    `import { handleSiteAnalyticsRequest } from ${JSON.stringify(path.resolve('worker/site-analytics.ts'))}
import { rollUpSiteAnalytics } from ${JSON.stringify(path.resolve('worker/site-analytics/rollup.ts'))}
const events = ${JSON.stringify(events)}
let queries = []
function engine(sql) {
  queries.push(sql)
  const from = sql.match(/timestamp >= toDateTime\\('([^']+)'\\)/)?.[1] ?? ${JSON.stringify(today)}
  const to = sql.match(/timestamp < toDateTime\\('([^']+)'\\)/)?.[1] ?? '9'
  const event = sql.match(/blob1 = '([^']+)'/)?.[1]
  const host = sql.match(/index1 = '([^']+)'/)?.[1]
  const fields = [...sql.matchAll(/(toStartOfInterval|index1|blob\\d+)(?:\\([^)]*\\))? AS (t|site|label)/g)]
  const groups = new Map()
  for (const row of events) {
    if (row.t < from || row.t >= to || (event && row.blobs[0] !== event) || (host && row.index1 !== host)) continue
    const values = Object.fromEntries(fields.map(([, source, name]) => [name,
      source === 'toStartOfInterval' ? row.t : source === 'index1' ? row.index1 : row.blobs[Number(source.slice(4)) - 1]]))
    const key = JSON.stringify(values)
    const group = groups.get(key) ?? { ...values, views: 0, seen: new Set() }
    group.views++
    group.seen.add(row.blobs[8])
    groups.set(key, group)
  }
  return [...groups.values()].map(({ seen, ...row }) => ({ ...row, views: String(row.views), visitors: String(seen.size) }))
}
globalThis.fetch = async (url, init) => {
  if (!String(url).startsWith('https://api.cloudflare.com/')) throw new Error('unexpected fetch ' + url)
  return Response.json({ data: engine(init.body) })
}
const ASSETS = { fetch: async () => Response.json({ 'index.css': 'index-0a1b2c3d.css' }) }
export default {
  async fetch(request, env) {
    const url = new URL(request.url)
    if (url.pathname === '/__test/setup') {
      for (const statement of ${JSON.stringify(statements)}) await env.SITE_ANALYTICS_HISTORY.prepare(statement).run()
      return new Response('ok')
    }
    if (url.pathname === '/__test/queries') {
      const seen = queries
      queries = []
      return Response.json(seen)
    }
    return (await handleSiteAnalyticsRequest(request, url, { ...env, ASSETS })) ?? new Response('not found', { status: 404 })
  },
  async scheduled(controller, env) {
    await rollUpSiteAnalytics(env, new Date(controller.scheduledTime))
  },
}
`,
  )
  server = createTestHarness({
    root: directory,
    workers: [
      {
        config: {
          name: 'site-analytics-test',
          main,
          compatibility_date: '2025-01-21',
          compatibility_flags: ['nodejs_compat'],
          vars: {
            ANALYTICS_ACCOUNT_ID: 'account',
            ANALYTICS_API_TOKEN: 'token',
            ANALYTICS_READ_KEY: 'k3y',
          },
          d1_databases: [
            {
              binding: 'SITE_ANALYTICS_HISTORY',
              database_name: 'site-analytics-test',
              database_id: '00000000-0000-0000-0000-000000000005',
            },
          ],
        },
      },
    ],
  })
  await server.listen()
  assert.equal((await call('/__test/setup')).status, 200)
})

after(async () => {
  await server?.close()
  if (directory) await rm(directory, { recursive: true, force: true })
})

function call(pathname: string, headers: Record<string, string> = {}) {
  assert.ok(server)
  return server.getWorker().fetch(`${origin}${pathname}`, { headers })
}

async function stats(query: string): Promise<SiteAnalyticsStats> {
  const response = await call(`/api/stats?${query}`, { Authorization: 'Bearer k3y' })
  assert.equal(response.status, 200)
  return (await response.json()) as SiteAnalyticsStats
}

test('the stats need the read key', async () => {
  assert.equal((await call('/api/stats')).status, 401)
  assert.equal((await call('/api/stats', { Authorization: 'Bearer wrong' })).status, 401)
})

test('all time joins the Plausible history and the collector without counting a visit twice', async () => {
  const all = await stats('period=all')
  // Apex 2 views on each of two days, shared 4 on each of two, then 2 a day for four days.
  assert.equal(all.totals.views, 2 * 2 + 2 * 4 + 4 * 2)
  // One visitor who reads two hosts is one visitor of the site.
  assert.equal(all.totals.visitors, 2 * 1 + 2 * 2 + 4)
  assert.equal(all.bucket, 'month')
  assert.equal(all.series[0].t, `${ago(400).slice(0, 7)}-01`)
  assert.equal(
    all.series.reduce((sum, point) => sum + point.views, 0),
    all.totals.views,
  )
  assert.deepEqual(all.pages, [
    { key: '/a%20%22b%22,%20c', views: 12, visitors: 6 },
    { key: '/new', views: 8, visitors: 4 },
  ])
  assert.deepEqual(all.devices, [{ key: 'Desktop', views: 20, visitors: 10 }])
  assert.deepEqual(all.os, [{ key: 'macOS', views: 20, visitors: 10 }])
  assert.deepEqual(all.outbound, [{ key: 'https://example.com/x', views: 4, visitors: 4 }])
  assert.deepEqual(all.notFound, [{ key: '/gone', views: 4, visitors: 4 }])
  assert.deepEqual(
    all.hosts.map(({ key, views }) => [key, views]),
    [
      [APEX, 12],
      [NOTES, 8],
    ],
  )
})

test('a host without its own export has no visitor total for those days', async () => {
  const notes = await stats(`period=30d&host=${NOTES}`)
  assert.deepEqual(notes.totals, { views: 10, visitors: null, live: 1 })
  assert.equal(notes.series.length, 30)
  assert.equal(notes.series.at(-1)?.visitors, 1)
  assert.deepEqual(notes.hosts, [{ key: NOTES, views: 10, visitors: null }])
})

test('the nightly rollup moves finished days to D1 and leaves the numbers unchanged', async () => {
  assert.ok(server)
  const queries = ['period=all', 'period=7d', `period=all&host=${APEX}`, `period=30d&host=${NOTES}`]
  const before = await Promise.all(queries.map(stats))
  for (let run = 0; run < 2; run++) {
    await server.getWorker().scheduled({ cron: '20 0 * * *', scheduledTime: new Date() })
    await call('/__test/queries')
    assert.deepEqual(await Promise.all(queries.map(stats)), before)
    const sent = (await (await call('/__test/queries')).json()) as string[]
    const ranged = sent.filter(sql => sql.includes('toDateTime'))
    assert.ok(ranged.length > 0)
    assert.ok(ranged.every(sql => sql.includes(`>= toDateTime('${today} 00:00:00')`)))
  }
})

test('the lists of the bars add up to the lists of the period', async () => {
  const views = (lists: SiteAnalyticsLists) =>
    Object.fromEntries(
      SITE_ANALYTICS_BREAKDOWNS.map(name => [
        name,
        lists[name].reduce((sum, row) => sum + row.views, 0),
      ]),
    )
  for (const period of ['7d', '12mo', 'all'] as const) {
    const whole = await stats(`period=${period}`)
    const sum = views(whole)
    for (const { t, views: expected } of whole.series.filter(point => point.views)) {
      const bar = await stats(`period=${period}&at=${t}`)
      assert.equal(views(bar).pages, expected)
      for (const name of SITE_ANALYTICS_BREAKDOWNS) sum[name] -= views(bar)[name]
    }
    assert.deepEqual(new Set(Object.values(sum)), new Set([0]))
  }
  for (const at of ['2026-02-31', "2026-01-01' OR 1", ago(400)]) {
    const response = await call(`/api/stats?period=12mo&at=${encodeURIComponent(at)}`, {
      Authorization: 'Bearer k3y',
    })
    assert.equal(response.status, new Date(`${at}T00:00:00Z`).getUTCDay() === 1 ? 200 : 400)
  }
})

test('the page links the built stylesheet and allows only its own scripts', async () => {
  const response = await call('/stats')
  const page = await response.text()
  const policy = response.headers.get('Content-Security-Policy') ?? ''
  const nonce = policy.match(/'nonce-([0-9a-f]+)'/)?.[1]
  assert.ok(nonce && page.includes(`<style nonce="${nonce}">`))
  assert.ok(page.includes('href="/index-0a1b2c3d.css"'))
  assert.doesNotMatch(policy, /unsafe-inline/)
  assert.equal(response.headers.get('X-Robots-Tag'), 'noindex, nofollow')
})
