import { readBody, ReadError } from './body'
import { timedFetch } from './timed-fetch'

const MAX_BYTES = 3_000_000
const MAX_SHOWN = 40_000
const MAX_PASSAGES = 20
const AROUND = 400
/** Less than this is usually a login or robot check, so it is worth trying another way. */
const MIN_TEXT = 200

export type Page = { title: string; text: string; links: string[] }
export type View = { find: string[]; from: number }

/**
 * Gets a page as Markdown: from the site itself if it offers that, or else from a real browser.
 * `thin` marks a page with hardly any text. Null means that neither way works, as with a PDF.
 */
export async function fetchPage(browser: BrowserRun, url: string) {
  const headers = {
    accept: 'text/markdown, text/html;q=0.8, text/plain;q=0.7',
    'user-agent': 'Mozilla/5.0 (compatible; chat-link-reader/1.0)',
  }
  const site = await timedFetch(url, { headers }, 15_000, async response => {
    const type = response.headers.get('content-type')?.split(';')[0]
    const plain = response.ok && (type === 'text/markdown' || type === 'text/plain')
    const text = plain ? await (await readBody(response, MAX_BYTES)).text() : null
    const html = response.ok && type === 'text/html'
    return { status: response.status, base: response.url || url, text, html }
  }).catch(error => {
    if (error instanceof ReadError) throw error
    return null
  })
  if (site?.status === 404 || site?.status === 410) {
    throw new ReadError('the page does not exist any more')
  }
  const markdown = site?.text ?? (site?.html ? await render(browser, url) : null)
  return site && markdown !== null ? toPage(markdown, site.base) : null
}

async function render(browser: BrowserRun, url: string) {
  try {
    const response = await browser.quickAction('markdown', {
      url,
      gotoOptions: { waitUntil: 'networkidle2', timeout: 20_000 },
      actionTimeout: 15_000,
      bestAttempt: true,
      rejectResourceTypes: ['image', 'media', 'font'],
    })
    const body = await response.json<{ success: boolean; result?: string }>()
    if (body.success && body.result) return body.result
    console.warn('browser could not read a page:', response.status)
  } catch (error) {
    console.warn('browser failed:', String(error))
  }
  return null
}

/** Drops images and links within the page, and completes relative links. */
function toPage(markdown: string, base: string): Page & { thin: boolean } {
  const links = new Set<string>()
  const text = markdown
    .replace(/!\[[^\]]*\]\([^)]*\)/g, '')
    .replace(/\[([^\]]*)\]\(<?([^)\s>]*)>?[^)]*\)/g, (_, label: string, target: string) => {
      const link = target.startsWith('#') ? null : URL.parse(target, base)
      if (!label.trim()) return ''
      if (!link || !/^https?:$/.test(link.protocol)) return label
      links.add(link.href)
      return `[${label}](${link.href})`
    })
    .replace(/[ \t]+$/gm, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
  const named = /^---\n[\s\S]*?^title:[ \t]*(.+)$[\s\S]*?^---$/m.exec(text.slice(0, 5000))?.[1]
  const title = named ?? /^#[ \t]+(.+)$/m.exec(text)?.[1] ?? ''
  return { title: tidyTitle(title), text, links: [...links], thin: text.length < MIN_TEXT }
}

/** A title is shown to the group, so it may not carry links or tag people. */
function tidyTitle(title: string) {
  const plain = title
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/https?:\/\/\S+/g, '')
    .replace(/["*_`\\@]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
  return plain.length > 90 ? `${plain.slice(0, 89).trimEnd()}…` : plain
}

/** What the model gets: one stretch of the page, or the passages that contain a term. */
export function showPage(page: Page, url: string, { find, from }: View) {
  const { text } = page
  const head = `title: ${page.title}\nlink: ${url}\nlength: ${text.length} characters\n`
  if (find.length) {
    const passages = findPassages(text, find)
    if (!passages.length) return `${head}\nNone of those words are on the page.`
    const shown = passages.slice(0, MAX_PASSAGES)
    const more = passages.length - shown.length
    return [
      head,
      ...shown.map(([start, end]) => `[from ${start}]\n${text.slice(start, end)}`),
      ...(more ? [`[${more} more passages match. Search for something narrower.]`] : []),
    ].join('\n')
  }
  const start = Math.min(Math.max(0, from), text.length)
  const end = Math.min(start + MAX_SHOWN, text.length)
  const rest = end < text.length ? `\n[The page goes on. Continue with from=${end}.]` : ''
  return `${head}\n${text.slice(start, end)}${rest}`
}

function findPassages(text: string, terms: string[]) {
  const lower = text.toLowerCase()
  const hits = terms
    .map(term => term.trim().toLowerCase())
    .filter(Boolean)
    .flatMap(term => {
      const at = []
      for (let i = lower.indexOf(term); i >= 0; i = lower.indexOf(term, i + term.length)) at.push(i)
      return at
    })
    .toSorted((a, b) => a - b)
  const passages: [number, number][] = []
  for (const hit of hits) {
    const last = passages.at(-1)
    const end = Math.min(text.length, hit + AROUND)
    if (last && hit - AROUND <= last[1]) last[1] = end
    else passages.push([Math.max(0, hit - AROUND), end])
  }
  return passages
}
