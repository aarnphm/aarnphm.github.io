import { currentNavSignal } from './nav-lifecycle'
import { transformHostInternalLinks } from './spa/link-policy'

const HEADING_SELECTOR = ':is(h1, h2, h3, h4, h5, h6)[id]'
// The collapse toggle spans the whole heading; other controls keep their own shift+click.
const CONTROL_SELECTOR = 'a[href]:not([data-role="anchor"]), button:not(.toggle-icons), input'
const SOURCE_SELECTOR =
  '[data-transclude-origin], .stacked-note[data-slug], .popover, .sidepanel-container[data-slug]'

let boundSignal: AbortSignal | undefined

function headingFromEvent(event: MouseEvent): HTMLElement | null {
  if (event.button !== 0 || !event.shiftKey) return null
  if (event.metaKey || event.ctrlKey || event.altKey) return null
  if (!(event.target instanceof Element)) return null
  const heading = event.target.closest<HTMLElement>(HEADING_SELECTOR)
  if (!heading || heading.closest('dialog, [role="dialog"], .search-container')) return null
  const control = event.target.closest(CONTROL_SELECTOR)
  return control && heading.contains(control) ? null : heading
}

function noteUrl(slug: string): URL {
  const link = document.createElement('a')
  link.className = 'internal'
  link.dataset.slug = slug
  link.href = `/${slug.replace(/(^|\/)index$/, '$1')}`
  const holder = document.createElement('div')
  holder.append(link)
  transformHostInternalLinks(holder)
  return new URL(link.href)
}

/** A heading shown inside another page links to the note it came from, under its original id. */
function headingUrl(heading: HTMLElement): URL {
  const source = heading.closest<HTMLElement>(SOURCE_SELECTOR)
  let url = new URL(window.location.href)
  let id = heading.id

  if (source) {
    id = id.replace(/^popover-/, '')
    const slug = source.dataset.transcludeOrigin ?? source.dataset.slug
    if (source.dataset.transcludeOrigin) id = id.replace(/^transclude-\d+-/, '')
    if (slug) {
      url = noteUrl(slug)
    } else {
      const link = document.querySelector<HTMLAnchorElement>(
        `a[data-popover-id="${CSS.escape(source.id)}"]`,
      )
      if (link) url = new URL(link.href)
    }
  }

  url.hash = id
  return url
}

function showToast(message: string) {
  const event: CustomEventMap['toast'] = new CustomEvent('toast', { detail: { message } })
  document.dispatchEvent(event)
}

async function copyHeadingLink(heading: HTMLElement, signal: AbortSignal) {
  let message = 'link copied'
  try {
    await navigator.clipboard.writeText(headingUrl(heading).href)
  } catch (error) {
    console.error('Could not copy heading link', error)
    message = 'could not copy link'
  }
  if (!signal.aborted) showToast(message)
}

document.addEventListener('nav', () => {
  const signal = currentNavSignal()
  if (boundSignal === signal) return
  boundSignal = signal

  // Shift+mousedown would extend the text selection to the heading.
  document.addEventListener(
    'mousedown',
    event => {
      if (headingFromEvent(event)) event.preventDefault()
    },
    { capture: true, signal },
  )
  // Capture runs before the heading's collapse toggle and the inline code copy.
  document.addEventListener(
    'click',
    event => {
      const heading = headingFromEvent(event)
      if (!heading) return
      event.preventDefault()
      event.stopPropagation()
      void copyHeadingLink(heading, signal)
    },
    { capture: true, signal },
  )
})
