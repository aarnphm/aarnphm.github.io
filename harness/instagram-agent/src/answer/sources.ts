import { timedFetch } from '../http'
import { cleanLink, linkKey, showLink, type Source, tidyTitle } from './links'

const MAX_SHOWN = 3
const MAX_TITLE = 60
const MAX_HEAD = 500_000
const WAIT_MS = 4_000
const KEEP_MS = 90 * 24 * 60 * 60_000

/** What a web answer was based on: the searches, and the links as Google gave them. */
export type Receipt = { searches: string[]; results: Source[]; shown: Source[] }

/**
 * Google cites a page by its site's name and a long redirect. This finds the page's own title and
 * address. The address is empty if the redirect cannot be followed. One page per site is enough.
 */
export function namePages(citations: Source[]) {
  const sites = new Map<string, Source>()
  for (const source of citations) if (!sites.has(source.title)) sites.set(source.title, source)
  return Promise.all([...sites.values()].slice(0, MAX_SHOWN).map(namePage))
}

async function namePage({ title: site, url: redirect }: Source): Promise<Source> {
  const target = await timedFetch(redirect, { redirect: 'manual' }, WAIT_MS, response =>
    URL.parse(response.headers.get('location') ?? '', redirect),
  ).catch(() => null)
  if (!target || !/^https?:$/.test(target.protocol) || target.href === redirect) {
    return { title: site, url: '' }
  }
  const headers = {
    accept: 'text/html',
    'user-agent': 'Mozilla/5.0 (compatible; chat-link-reader/1.0)',
  }
  const title = await timedFetch(target.href, { headers }, WAIT_MS, readTitle).catch(() => '')
  return { title: title || site, url: cleanLink(target.href) }
}

/** The title of a web page, without the site's name after a bar. */
async function readTitle(response: Response) {
  if (!response.ok || !response.headers.get('content-type')?.startsWith('text/html')) return ''
  const decoder = new TextDecoder()
  let html = ''
  for await (const chunk of (response.body ?? []) as unknown as AsyncIterable<Uint8Array>) {
    html += decoder.decode(chunk, { stream: true })
    const title = /<title[^>]*>([^<]*)<\/title>/i.exec(html)?.[1]
    if (title !== undefined) return tidyTitle(decode(title).split(' | ')[0]!, MAX_TITLE)
    if (html.length > MAX_HEAD) break
  }
  return ''
}

const NAMED: Record<string, string> = {
  amp: '&',
  apos: "'",
  gt: '>',
  hellip: '…',
  lt: '<',
  mdash: '—',
  nbsp: ' ',
  ndash: '–',
  quot: '"',
  rsquo: '’',
}

function decode(html: string) {
  return html.replace(/&(?:#(\d{1,6})|#x([\da-f]{1,5})|(\w+));/gi, (match, dec, hex, name) => {
    if (name) return NAMED[name] ?? match
    return String.fromCodePoint(dec ? Number(dec) : Number.parseInt(hex, 16))
  })
}

/** The message under a web answer: one line per page, linked like any other link. */
export function sourceList(sources: Source[], limit: number) {
  const unique = [...new Map(sources.map(source => [linkKey(source.url || source.title), source]))]
    .map(([, source]) => source)
    .slice(0, MAX_SHOWN)
  if (!unique.length) return null
  let list = unique.length === 1 ? 'Source' : 'Sources'
  for (const { title, url } of unique) {
    const next = `${list}\n${url ? showLink(title, url) : title}`
    if (next.length <= limit) list = next
  }
  return list
}

/** Keeps the receipts of web answers for 90 days. The group does not see them. */
export class Receipts {
  constructor(private sql: SqlStorage) {
    this.sql.exec(`CREATE TABLE IF NOT EXISTS receipts (
      message_id TEXT PRIMARY KEY, at INTEGER NOT NULL, receipt TEXT NOT NULL
    )`)
  }

  save(id: string, receipt: Receipt) {
    this.sql.exec('DELETE FROM receipts WHERE at < ?', Date.now() - KEEP_MS)
    this.sql.exec(
      'INSERT OR REPLACE INTO receipts (message_id, at, receipt) VALUES (?, ?, ?)',
      id,
      Date.now(),
      JSON.stringify(receipt),
    )
  }

  newest() {
    return this.sql
      .exec<{ at: number; question: string | null; receipt: string }>(
        `SELECT r.at, m.text AS question, r.receipt
         FROM receipts r LEFT JOIN messages m ON m.id = r.message_id ORDER BY r.at DESC LIMIT 50`,
      )
      .toArray()
      .map(({ receipt, ...row }) => ({ ...row, ...(JSON.parse(receipt) as Receipt) }))
  }
}
