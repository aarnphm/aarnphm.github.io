import DOMPurify from 'dompurify'
import FlexSearch from 'flexsearch'
import type { Link } from '../../types/curius'
import { LCG } from '../../util/helpers'
import { encode, highlight } from '../../util/search-text'
import { fetchLinksHeaders, _SENTINEL } from './curius'
import { bindCuriusPreview } from './curius-preview'
import { registerEscapeHandler } from './escape-handler'
import { currentNavSignal } from './nav-lifecycle'

type SearchLink = Pick<Link, 'link' | 'title' | 'snippet'> & { id: number }

const makeIndex = () =>
  new FlexSearch.Document({
    tokenize: 'forward',
    encode,
    document: {
      id: 'id',
      index: [
        { field: 'title', tokenize: 'forward' },
        { field: 'link', tokenize: 'forward' },
        { field: 'snippet', tokenize: 'forward' },
      ],
    },
  })

const numSearchResults = 20

// Use current date as seed to get same equation for whole day
const now = new Date()
const seed = now.getFullYear() * 10000 + (now.getMonth() + 1) * 100 + now.getDate()
const rng = new LCG(seed)

export async function curiusSearch(searchData: SearchLink[]) {
  const signal = currentNavSignal()
  let searchRevision = 0
  const sampleLinks = rng.shuffle(searchData).slice(0, 20)
  const index = makeIndex()
  await Promise.all(
    searchData.map(({ title, link, snippet }, id) => index.addAsync({ id, title, link, snippet })),
  )
  if (signal.aborted) return

  const bar = document.querySelector<HTMLInputElement>('#curius-bar')
  const container = document.querySelector<HTMLDivElement>('#curius-search-container')

  async function onType() {
    const revision = ++searchRevision
    const term = bar?.value ?? ''
    container?.classList.toggle('active', term !== '')
    const searchResults = await index.searchAsync({
      query: term,
      limit: numSearchResults,
      index: ['title', 'snippet', 'link'],
    })
    if (signal.aborted || !container?.isConnected || revision !== searchRevision) return
    const allIds = new Set<number>()
    for (const result of searchResults)
      for (const id of result.result) if (typeof id === 'number') allIds.add(id)

    displayLinks(
      [...allIds].map(id => searchData[id]),
      term,
    )
  }

  function displayLinks(links: SearchLink[], term = '') {
    if (!container) return
    container.replaceChildren()

    if (links.length === 0) {
      container.innerHTML = `<a class="curius-search-link"><span class="curius-search-title">No results found.</span><p class="curius-search-snippet">Try another search term?</p></a>`
    } else {
      container.append(...links.map(link => createSearchLinks(link, term)))
    }
  }

  function shortcutHandler(e: HTMLElementEventMap['keydown']) {
    if (e.defaultPrevented || (e.target instanceof Element && e.target.closest('#curius-preview')))
      return
    if (e.key === 'k' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault()
      const searchBarOpen = container?.classList.contains('active')
      if (searchBarOpen) {
        hideLinks()
      } else {
        showLinks(sampleLinks)
      }
      return
    }

    if (!container?.classList.contains('active') || e.ctrlKey || e.metaKey || e.altKey) return
    if (e.key === 'Enter') {
      if (e.shiftKey) return
      if (container?.contains(document.activeElement)) {
        if (document.activeElement instanceof HTMLElement) document.activeElement.click()
      } else {
        const anchor = container?.querySelector<HTMLAnchorElement>('.curius-search-link')
        anchor?.click()
      }
    } else if (e.key === 'ArrowUp' || (e.shiftKey && e.key === 'Tab')) {
      e.preventDefault()
      // When first pressing ArrowDown, results wont contain the active element, so focus first element
      if (container?.contains(document.activeElement)) {
        const prevResult = document.activeElement?.previousElementSibling
        if (prevResult instanceof HTMLElement) prevResult.focus()
      }
    } else if (e.key === 'ArrowDown' || e.key === 'Tab') {
      e.preventDefault()

      // When first pressing ArrowDown, results wont contain the active element, so focus first element
      if (!container?.contains(document.activeElement)) {
        const firstResult = container?.querySelector<HTMLAnchorElement>('.curius-search-link')
        firstResult?.focus()
      } else {
        // If an element in results-container already has focus, focus next one
        const nextResult = document.activeElement?.nextElementSibling
        if (nextResult instanceof HTMLElement) nextResult.focus()
      }
    }
  }

  function onClick() {
    if (bar?.classList.contains('active')) return
    const searchBarOpen = container?.classList.contains('active')
    if (searchBarOpen) {
      hideLinks()
    } else {
      showLinks(sampleLinks)
    }
  }

  function showLinks(links: SearchLink[]) {
    if (!container) return
    searchRevision++
    container?.classList.add('active')
    bar?.focus()
    bar?.scrollIntoView({ behavior: 'smooth' })
    displayLinks(links)
  }

  function hideLinks() {
    searchRevision++
    if (container) container.classList.remove('active')
    if (bar) bar.value = ''
  }

  function createSearchLinks(link: SearchLink, term: string): HTMLAnchorElement {
    const curiusLink = document.createElement('a')
    curiusLink.classList.add('curius-search-link')
    curiusLink.target = '_blank'
    curiusLink.rel = 'noopener noreferrer'
    curiusLink.href = link.link
    const title = term ? highlight(term, link.title) : link.title
    const snippet = term ? highlight(term, link.snippet, true) : link.snippet
    curiusLink.innerHTML = DOMPurify.sanitize(
      `<span class="curius-search-title">${title}</span><p class="curius-search-snippet">${snippet}</p>`,
      { ALLOWED_TAGS: ['span', 'p'], ALLOWED_ATTR: ['class'] },
    )
    bindCuriusPreview({ ..._SENTINEL, ...link }, curiusLink)

    const onClick = (e: MouseEvent) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
      hideLinks()
    }

    curiusLink.addEventListener('click', onClick, { signal })

    return curiusLink
  }

  document.addEventListener('keydown', shortcutHandler)
  window.addCleanup(() => document.removeEventListener('keydown', shortcutHandler))
  bar?.addEventListener('input', onType)
  window.addCleanup(() => bar?.removeEventListener('input', onType))
  bar?.addEventListener('click', onClick)
  window.addCleanup(() => bar?.removeEventListener('click', onClick))

  registerEscapeHandler(container, hideLinks)

  if (bar?.value) await onType()
}

export async function fetchSearchLinks() {
  try {
    const resp = await fetch('/api/curius?query=searchLinks', {
      ...fetchLinksHeaders,
      signal: currentNavSignal(),
    })
    if (!resp.ok) {
      throw new Error('Failed to get searchLinks from curius')
    }
    const data: { links?: SearchLink[] } = await resp.json()
    if (data === undefined || data.links === undefined) {
      throw new Error('No searchLinks data')
    }
    return data.links
  } catch (err) {
    console.error(err)
    return []
  }
}
