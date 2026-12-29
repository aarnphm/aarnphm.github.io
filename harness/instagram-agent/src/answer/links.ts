export type Source = { title: string; url: string }

const URLS = /https?:\/\/[^\s<>"'`|\\^{}[\]]+/g
const TRACKING = /^(utm_\w+|igsh|igshid|img_index|fbclid|gclid|si|mc_eid|ref_src)$/
const MAX_SOURCES = 3

/** Links in text, without the punctuation that follows them in a sentence. */
export function linksIn(text: string) {
  return (text.match(URLS) ?? []).map(trimLink)
}

function trimLink(url: string): string {
  const link = url.replace(/[.,;:!?*]+$/, '')
  const unopened = link.endsWith(')') && !link.includes('(')
  return unopened ? trimLink(link.slice(0, -1)) : link
}

/** One spelling per page, so a link matches with or without tracking tags and a final slash. */
export function linkKey(url: string) {
  try {
    const parsed = new URL(url)
    const host = parsed.host.replace(/^www\./, '')
    return `${host}${parsed.pathname.replace(/\/$/, '')}${clean(parsed).search}`
  } catch {
    return url
  }
}

/** The link without tracking tags. */
export const cleanLink = (url: string) => clean(new URL(url)).href

function clean(url: URL) {
  const copy = new URL(url)
  for (const name of Array.from(copy.searchParams.keys())) {
    if (TRACKING.test(name)) copy.searchParams.delete(name)
  }
  return copy
}

/**
 * Turns Markdown links into plain ones, and keeps only links that came from the chat, an opened
 * page or a search, spelled as they were there. A link the model made up becomes the name of its
 * site.
 */
export function tidyLinks(text: string, known: Iterable<string>) {
  const keys = new Map<string, string>()
  for (const url of known) if (!keys.has(linkKey(url))) keys.set(linkKey(url), url)
  const show = (url: string) => {
    if (!URL.canParse(url)) return url
    const link = keys.get(linkKey(url))
    return link ? cleanLink(link) : new URL(url).host.replace(/^www\./, '')
  }
  const plain = text.replace(
    /\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g,
    (_, label: string, url: string) =>
      !keys.has(linkKey(url)) || label === url ? (label === url ? url : label) : `${label}: ${url}`,
  )
  return plain.replace(URLS, match => {
    const link = trimLink(match)
    return show(link) + match.slice(link.length)
  })
}

/**
 * The message that follows an answer from the web. Google's terms want its result links shown as
 * given, with the searches, so neither is shortened or resolved.
 */
export function sourceList(sources: Source[], searches: string[], limit: number) {
  const unique = new Map<string, Source>()
  for (const source of sources) if (!unique.has(source.title)) unique.set(source.title, source)
  if (!unique.size) return null
  let list = 'Sources'
  for (const { title, url } of [...unique.values()].slice(0, MAX_SOURCES)) {
    const next = `${list}\n${title}\n${url}`
    if (next.length <= limit) list = next
  }
  if (searches.length) {
    const next = `${list}\nGoogle searches: ${[...new Set(searches)].join('; ')}`
    if (next.length <= limit) list = next
  }
  return list
}
