import {
  isSiteAnalyticsHost,
  missingPagePath,
  pagePath,
  shiftDay,
  SITE_ANALYTICS_HOSTS,
  trafficSource,
  type SiteAnalyticsBreakdown,
} from '../../util/site-analytics'

/** Turns Plausible's site exports into rows of `site_analytics_daily` (migrations/site-analytics). */

export type HistoryRow = {
  day: string
  /** A hostname, or `all`. */
  site: string
  report: 'totals' | SiteAnalyticsBreakdown
  label: string
  views: number
  visitors: number | null
}

/** Reads one report of an export, such as `pages`, as CSV text. */
export type PlausibleExport = { name: string; read: (report: string) => string }

type CsvRecord = Record<string, string>

export function parseCsv(text: string): CsvRecord[] {
  const rows: string[][] = []
  let row: string[] = []
  // A field is quoted, with "" for a quote, or runs to the next comma or line end.
  const field = /(?:"((?:[^"]|"")*)"|([^,\r\n]*))(,|\r?\n|$)/g
  for (let match = field.exec(text); match; match = field.exec(text)) {
    row.push(match[1] === undefined ? match[2] : match[1].replaceAll('""', '"'))
    if (match[3] !== ',') {
      if (row.length > 1 || row[0]) rows.push(row)
      row = []
      if (field.lastIndex >= text.length) break
    }
  }
  const [head, ...body] = rows
  return body.map(values => Object.fromEntries(head.map((name, i) => [name, values[i] ?? ''])))
}

const SYSTEMS: Record<string, string> = {
  '': 'Other',
  Mac: 'macOS',
  'GNU/Linux': 'Linux',
  Ubuntu: 'Linux',
  'Chrome OS': 'ChromeOS',
  iPadOS: 'iOS',
}
const BROWSERS: Record<string, string> = {
  '': 'Other',
  'Microsoft Edge': 'Edge',
  'Samsung Browser': 'Samsung Internet',
}
const DEVICES: Record<string, string> = { '': 'Unknown', Laptop: 'Desktop' }

function encodedPath(page: string): string {
  try {
    return pagePath(new URL(page, 'https://aarnphm.xyz').pathname)
  } catch {
    return pagePath(page)
  }
}

function sourceLabel({ utm_source, referrer, source }: CsvRecord): string {
  // Plausible drops https:// but keeps other schemes, such as android-app://.
  const url = referrer && !referrer.includes('://') ? `https://${referrer}` : referrer
  const known = trafficSource(utm_source, url || null)
  if (known || referrer || source === 'Direct / None') return known
  return trafficSource(source, null)
}

function outboundTarget(link: string): string {
  try {
    const url = new URL(link)
    return `${url.origin}${url.pathname}`.slice(0, 1024)
  } catch {
    return link.slice(0, 1024)
  }
}

/** Early 404 events carried no path and were exported with the label `404`. */
const missingLabel = (value: string) =>
  value.startsWith('/') ? missingPagePath(value) : 'path not recorded'

type Rows = {
  add: (
    row: Pick<HistoryRow, 'day' | 'site' | 'report' | 'label'>,
    views: string,
    visitors: string | null,
  ) => void
  values: () => HistoryRow[]
}

function collect(): Rows {
  const rows = new Map<string, HistoryRow>()
  return {
    add(row, views, visitors) {
      const key = [row.site, row.report, row.day, row.label].join('\0')
      const seen = rows.get(key) ?? { ...row, views: 0, visitors: 0 }
      seen.views += Number(views)
      seen.visitors =
        visitors === null || seen.visitors === null ? null : seen.visitors + Number(visitors)
      rows.set(key, seen)
    },
    values: () => [...rows.values()],
  }
}

/** Every report of one export for the days from `first` to `last`, filed under `site`. */
function addReports(
  rows: Rows,
  read: PlausibleExport['read'],
  site: string,
  first: string,
  last: string,
) {
  const records = (report: string) =>
    parseCsv(read(report)).filter(({ date }) => date >= first && date <= last)
  const breakdown = (
    csv: string,
    report: HistoryRow['report'],
    label: (record: CsvRecord) => string,
  ) => {
    for (const record of records(csv)) {
      rows.add(
        { day: record.date, site, report, label: label(record) },
        record.pageviews,
        record.visitors,
      )
    }
  }
  breakdown('visitors', 'totals', () => '')
  breakdown('pages', 'pages', record => encodedPath(record.page))
  breakdown('sources', 'sources', sourceLabel)
  breakdown('locations', 'countries', record => record.country || 'XX')
  breakdown('devices', 'devices', ({ device }) => DEVICES[device] ?? device)
  breakdown('browsers', 'browsers', ({ browser }) => BROWSERS[browser] ?? browser)
  breakdown('operating_systems', 'os', ({ operating_system: os }) => SYSTEMS[os] ?? os)
  for (const { date: day, name, link_url, events, visitors } of records('custom_events')) {
    if (name !== 'Outbound Link: Click') continue
    const label = outboundTarget(link_url)
    // The collector does not count links between the site's own hosts.
    if (URL.canParse(label) && isSiteAnalyticsHost(new URL(label).hostname)) continue
    rows.add({ day, site, report: 'outbound', label }, events, visitors)
  }
  for (const { date: day, property, value, events, visitors } of records('custom_props')) {
    if (property !== 'path') continue
    rows.add({ day, site, report: 'notFound', label: missingLabel(value) }, events, visitors)
  }
  if (site !== 'all') return
  for (const { date: day, hostname, pageviews } of records('pages')) {
    const label = isSiteAnalyticsHost(hostname) ? hostname : 'other'
    rows.add({ day, site, report: 'hosts', label }, pageviews, null)
  }
}

/** Per-host pages of an export that counted several hosts, which has no other report per host. */
function addHostPages(rows: Rows, read: PlausibleExport['read'], hosts: Set<string>) {
  for (const { date: day, hostname: site, page, pageviews, visitors } of parseCsv(read('pages'))) {
    if (!hosts.has(site)) continue
    rows.add({ day, site, report: 'pages', label: encodedPath(page) }, pageviews, visitors)
    rows.add({ day, site, report: 'totals', label: '' }, pageviews, null)
  }
}

/**
 * The old page script sent each event to a Plausible site for the apex and to one that counted
 * every host. The two overlap, so they are never added: `all` is the apex export until the shared
 * one starts, then the shared one.
 */
export function plausibleHistory(exports: PlausibleExport[]): HistoryRow[] {
  const described = exports.map(item => {
    const pages = parseCsv(item.read('pages'))
    const hosts = new Set(pages.map(page => page.hostname).filter(isSiteAnalyticsHost))
    const days = pages.map(page => page.date).sort()
    return { ...item, hosts, first: days[0], last: days.at(-1) ?? '' }
  })
  const [apex] = SITE_ANALYTICS_HOSTS
  const single = described.find(({ hosts }) => hosts.size === 1 && hosts.has(apex))
  const shared = described.find(({ hosts }) => hosts.size > 1)
  if (!single || !shared || described.length !== 2) {
    throw new Error(`expected one export of ${apex} alone and one that counts every host`)
  }
  const rows = collect()
  addReports(rows, single.read, apex, single.first, single.last)
  // The shared site was set up during its first day.
  addReports(rows, single.read, 'all', single.first, shared.first)
  addReports(rows, shared.read, 'all', shiftDay(shared.first, 1), shared.last)
  addHostPages(rows, shared.read, new Set(SITE_ANALYTICS_HOSTS.slice(1)))
  return rows.values()
}

const quote = (value: string | number | null) =>
  typeof value === 'string' ? `'${value.replaceAll('\0', '').replaceAll("'", "''")}'` : `${value}`

/** D1 rejects a statement over 100 kB. */
const STATEMENT_BYTES = 90_000

/** Days from `since` up to, not including, `before`. */
export type DayRange = { since: string; before: string }

export const ALL_DAYS: DayRange = { since: '0000-01-01', before: '9999-12-31' }

export const rowsWithin = (rows: HistoryRow[], { since, before }: DayRange) =>
  rows.filter(({ day }) => day >= since && day < before)

/** SQL that replaces the imported days in `range`, so it can be run again or in parts. */
export function historySql(rows: HistoryRow[], range: DayRange = ALL_DAYS): string {
  const statements = [
    `DELETE FROM site_analytics_daily WHERE origin = 'plausible' AND day >= ${quote(range.since)} AND day < ${quote(range.before)};`,
  ]
  let values: string[] = []
  let size = 0
  const flush = () => {
    if (!values.length) return
    statements.push(
      `INSERT INTO site_analytics_daily (day, site, report, label, origin, views, visitors) VALUES\n${values.join(',\n')};`,
    )
    values = []
    size = 0
  }
  for (const { day, site, report, label, views, visitors } of rowsWithin(rows, range)) {
    const value = `(${[day, site, report, label, 'plausible', views, visitors].map(quote).join(',')})`
    const bytes = Buffer.byteLength(value) + 2
    if (size + bytes > STATEMENT_BYTES) flush()
    values.push(value)
    size += bytes
  }
  flush()
  return `${statements.join('\n')}\n`
}
