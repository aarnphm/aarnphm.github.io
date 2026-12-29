export type Source = { title: string; url: string }

const URLS = /https?:\/\/[^\s<>"'`|\\^{}[\]]+/g
/** Markdown links, or bare ones. */
const LINKS = new RegExp(`\\[([^\\]\\n]+)\\]\\((https?:\\/\\/[^\\s)]+)\\)|${URLS.source}`, 'g')
const TRACKING = /^(utm_\w+|igsh|igshid|img_index|fbclid|gclid|si|mc_eid|ref_src)$/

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

/** A link as people in the chat see it. Brackets inside it would end it early. */
export function showLink(title: string, url: string) {
  const target = url.replaceAll('(', '%28').replaceAll(')', '%29')
  return `[${title.replace(/[[\]]/g, '')}](${target})`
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
 * Keeps only links that came from the chat, an opened page or a search, spelled as they were there.
 * A link the model made up becomes its label, or the name of its site.
 */
export function tidyLinks(text: string, known: Iterable<string>) {
  const links = new Map<string, string>()
  for (const url of known) if (!links.has(linkKey(url))) links.set(linkKey(url), url)
  return text.replace(LINKS, (match: string, label: string | undefined, target: string) => {
    const url = label ? target : trimLink(match)
    if (!URL.canParse(url)) return match
    const link = links.get(linkKey(url))
    const named = label && label !== url
    if (link && named) return showLink(label, cleanLink(link))
    const plain = link ? cleanLink(link) : new URL(url).host.replace(/^www\./, '')
    return named ? label : plain + (label ? '' : match.slice(url.length))
  })
}

/** A title is shown to the group, so it may not carry links or tag people. */
export function tidyTitle(title: string, limit = 90) {
  const plain = title
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/https?:\/\/\S+/g, '')
    .replace(/["*_`\\@]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
  return plain.length > limit ? `${plain.slice(0, limit - 1).trimEnd()}…` : plain
}
