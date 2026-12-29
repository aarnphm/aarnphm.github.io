import { defaultTranslation, i18n, TRANSLATIONS, type ValidLocale } from '../../i18n'
import { Link, CuriusResponse, Trail, TrailInfo } from '../../types/curius'
import { activateCuriusLink, bindCuriusPreview, isCuriusPrimaryClick } from './curius-preview'
import { curiusSourceIcon } from './curius-source-icon'
import { currentNavSignal } from './nav-lifecycle'

const CURIUS_HOST = 'https://curius.app'
export const CURIUS = `${CURIUS_HOST}/aaron-pham`
const topicUrl = (slug: string) => `${CURIUS}/${encodeURIComponent(slug)}`
const externalLinkRegex = /^(?:https?:\/\/)?(?:www\.)?([^/]+)/

export const fetchLinksHeaders: RequestInit = {
  method: 'GET',
  headers: { 'Content-Type': 'application/json' },
}

export const _SENTINEL: Link = {
  id: 0,
  link: '',
  title: '',
  favorite: false,
  snippet: '',
  toRead: false,
  createdBy: 0,
  metadata: { full_text: '', author: '', page_type: '' },
  createdDate: '',
  modifiedDate: '',
  lastCrawled: null,
  trails: [],
  comments: [],
  mentions: [],
  topics: [],
  highlights: [],
  userIds: [],
}

function extractApexDomain(url: string) {
  const match = url.match(externalLinkRegex)
  return match ? match[1] : ''
}

export function createLinkEl(Link: Link): HTMLLIElement {
  const curiusItem = document.createElement('li')
  curiusItem.id = `curius-item-${Link.id}`
  curiusItem.classList.add('curius-item')

  const createMetadata = (Link: Link): HTMLDivElement => {
    const item = document.createElement('div')
    item.classList.add('curius-item-metadata')

    const tags = document.createElement('ul')
    tags.classList.add('curius-item-tags')
    for (const topic of Link.topics) {
      if (!topic.public) continue
      const item = document.createElement('li')
      const anchor = document.createElement('a')
      anchor.href = topicUrl(topic.slug)
      anchor.textContent = topic.topic
      anchor.target = '_blank'
      anchor.rel = 'noopener noreferrer'
      item.appendChild(anchor)
      tags.appendChild(item)
    }

    const misc = document.createElement('div')
    misc.id = `curius-misc-${Link.id}`
    if (Link.createdDate) {
      const span = document.createElement('span')
      span.id = `curius-span-${Link.id}`
      const time = document.createElement('time')
      time.dateTime = Link.modifiedDate ?? Link.createdDate
      time.title = new Date(time.dateTime).toUTCString()
      time.textContent = timeSince(Link.createdDate)
      span.appendChild(time)
      misc.appendChild(span)
    }

    if (Link.highlights.length > 0) {
      const highlights = document.createElement('div')
      highlights.id = `curius-highlights-${Link.id}`
      highlights.textContent = `${Link.highlights.length} ${Link.highlights.length === 1 ? 'highlight' : 'highlights'}`
      misc.appendChild(highlights)

      const modal = document.getElementById('highlight-modal')
      const modalList = document.getElementById('highlight-modal-list')

      const onMouseEnter = () => {
        const highlightsData = Link.highlights

        if (!modal || !modalList) return
        // clear the previous modal
        modalList.innerHTML = ''

        highlightsData.forEach(highlight => {
          let hiItem = document.createElement('li')
          hiItem.textContent = highlight.highlight
          modalList.appendChild(hiItem)
        })
        modal.style.visibility = 'visible'
        modal.classList.add('active')
      }

      const onMouseLeave = () => {
        if (!modal) return
        modal.style.visibility = 'hidden'
        modal.classList.remove('active')
      }

      const onMouseMove = ({ pageX, pageY }: MouseEvent) => {
        if (!modal) return
        modal.classList.add('active')
        modal.style.left = `${pageX + 10}px`
        modal.style.top = `${pageY + 10}px`
      }

      const signal = currentNavSignal()
      highlights.addEventListener('mouseenter', onMouseEnter, { signal })
      highlights.addEventListener('mouseleave', onMouseLeave, { signal })
      highlights.addEventListener('mousemove', onMouseMove, { signal })
    }

    item.append(tags, misc)
    return item
  }

  curiusItem.append(createTitle({ Link, addFaIcon: true }), createMetadata(Link))
  curiusItem.dataset.items = JSON.stringify(true)

  const onClick = (event: MouseEvent) => {
    if (event.defaultPrevented || !isCuriusPrimaryClick(event)) return
    if (
      event.target instanceof Element &&
      event.target.closest('a, button, [id^="curius-highlights-"]')
    )
      return
    event.preventDefault()
    activateCuriusLink(
      Link,
      curiusItem.querySelector<HTMLAnchorElement>('.curius-item-link > a') ?? curiusItem,
      event.shiftKey,
    )
  }

  curiusItem.addEventListener('click', onClick, { signal: currentNavSignal() })

  return curiusItem
}

export function timeSince(date: Date | string) {
  const now = new Date()
  const dateObject = date instanceof Date ? date : new Date(date)
  const diff = Math.floor((now.getTime() - dateObject.getTime()) / 1000)
  const days = Math.floor(diff / (3600 * 24))
  const hours = Math.floor((diff % (3600 * 24)) / 3600)
  const minutes = Math.floor((diff % 3600) / 60)

  if (days > 1) {
    return `${days} days ago`
  } else if (days === 1) {
    return `1 day ago`
  } else if (hours > 1) {
    return `${hours} hours ago`
  } else if (hours === 1) {
    return `1 hour ago`
  } else if (minutes > 1) {
    return `${minutes} minutes ago`
  } else if (minutes === 1) {
    return `1 minute ago`
  } else {
    return `just now`
  }
}

interface Title {
  Link: Link
  elementType?: 'div' | 'li'
  addFaIcon?: boolean
}

const defaultTitle: Title = { Link: _SENTINEL, elementType: 'div', addFaIcon: false }

export const createTitle = (userOpts: Title): HTMLDivElement | HTMLLIElement => {
  const { Link, elementType, addFaIcon } = { ...defaultTitle, ...userOpts }

  if (elementType === undefined) throw new Error('Element type is undefined')

  const item = document.createElement(elementType)
  item.classList.add('curius-item-title')

  const header = document.createElement('div')
  header.classList.add('curius-item-link')

  const link = document.createElement('a')
  Object.assign(link, {
    href: Link.link,
    target: '_blank',
    rel: 'noopener noreferrer',
    textContent: Link.title,
  })
  bindCuriusPreview(Link, link)
  header.appendChild(link)

  const address = document.createElement('div')
  address.classList.add('curius-item-address')
  address.textContent = extractApexDomain(Link.link)

  if (addFaIcon) {
    const faIcon = document.createElement('div')
    faIcon.classList.add('curius-item-fa')
    faIcon.innerHTML = curiusSourceIcon(Link.link)
    item.appendChild(faIcon)
  }

  item.append(header, address)
  const itemIcon = document.createElement('div')
  itemIcon.classList.add('curius-item-icons')

  if (Link.favorite) {
    const icon = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
    icon.setAttribute('fill', 'currentColor')
    icon.setAttribute('preserveAspectRatio', 'xMidYMid meet')
    icon.setAttribute('height', '1rem')
    icon.setAttribute('width', '1rem')
    icon.setAttribute('viewBox', '0 0 40 40')
    icon.setAttribute('class', 'favorite-icon')
    icon.style.verticalAlign = 'unset'

    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g')
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path')
    path.setAttribute('stroke-width', '5')
    path.setAttribute('fill', 'rgb(236, 180, 19)')
    path.setAttribute(
      'd',
      'm5.2 18.8l6 5.5-1.7 7.7c-0.2 1 0.2 2 1 2.5 0.3 0.3 0.8 0.5 1.3 0.5 0.4 0 0.7 0 1-0.2 0 0 0.2 0 0.2-0.1l6.8-3.9 6.9 3.9s0.1 0 0.1 0.1c0.9 0.4 1.9 0.4 2.5-0.1 0.9-0.5 1.2-1.5 1-2.5l-1.6-7.7c0.6-0.5 1.6-1.5 2.6-2.5l3.2-2.8 0.2-0.2c0.6-0.7 0.8-1.7 0.5-2.5s-1-1.5-2-1.7h-0.2l-7.8-0.8-3.2-7.2s0-0.1-0.2-0.1c-0.1-1.2-1-1.7-1.8-1.7s-1.7 0.5-2.2 1.3c0 0 0 0.2-0.1 0.2l-3.2 7.2-7.8 0.8h-0.2c-0.8 0.2-1.7 0.8-2 1.7-0.2 1 0 2 0.7 2.6z',
    )

    g.appendChild(path)
    icon.appendChild(g)
    itemIcon.appendChild(icon)
  }

  if (Link.favorite) item.appendChild(itemIcon)

  return item
}

export async function fetchFollowing() {
  try {
    const resp = await fetch('/api/curius?query=following', fetchLinksHeaders)
    if (!resp.ok) {
      throw new Error('Failed to get followings from curius')
    }
    const data: CuriusResponse = await resp.json()
    if (data === undefined || data.following === undefined) {
      throw new Error('No following data')
    }
    return data.following
  } catch (err) {
    console.error(err)
  }
}

export async function fetchCuriusLinks(): Promise<CuriusResponse | undefined> {
  try {
    const resp = await fetch('/api/curius?query=links', fetchLinksHeaders)
    if (!resp.ok) {
      throw new Error('Failed to get links from curius')
    }
    const data: CuriusResponse = await resp.json()
    if (data === undefined || data.links === undefined) {
      throw new Error('Failed to fetch links')
    }
    return data
  } catch (error) {
    console.error(error)
  }
}

export async function createTrailMetadata(res: CuriusResponse): Promise<Map<string, TrailInfo>> {
  const trailMetadata = new Map<string, TrailInfo>()
  const sidebar = document.querySelector<HTMLElement>('.curius-trail')
  const trails = res.trails?.slice(0, Number(sidebar?.dataset.numTrails ?? 4)) ?? []

  if (trails.length > 0) {
    const signal = currentNavSignal()
    const trailCollections = await Promise.all(
      trails.map(async trail => {
        const resp = await fetch(
          `/api/curius?query=trails&name=${encodeURIComponent(trail.hash)}`,
          { ...fetchLinksHeaders, signal },
        )
        if (!resp.ok) throw new Error('Failed to load Curius trail')
        const page: CuriusResponse = await resp.json()
        return { trail, links: page.links ?? [] }
      }),
    )
    trailCollections.forEach(({ trail, links }) => {
      if (links.length === 0) return
      const trailName = trail.trailName

      if (!trailMetadata.has(trailName)) {
        trailMetadata.set(trailName, { trail, links: new Map() })
      }

      const trailBucket = trailMetadata.get(trailName)
      if (!trailBucket) return

      links.forEach(link => {
        const linkId = typeof link.id === 'number' ? link.id : NaN
        if (Number.isNaN(linkId)) return
        if (!trailBucket.links.has(linkId)) {
          trailBucket.links.set(linkId, link)
        }
      })
    })
  }

  if (trailMetadata.size === 0) {
    const links = res.links ?? []
    links
      .filter(link => link.trails.length > 0)
      .forEach(link => {
        link.trails.forEach(trail => {
          if (!trailMetadata.has(trail.trailName)) {
            trailMetadata.set(trail.trailName, { trail, links: new Map() })
          }
          const trailBucket = trailMetadata.get(trail.trailName)
          if (!trailBucket) return

          const linkId = link.id
          if (typeof linkId === 'number') {
            trailBucket.links.set(linkId, link)
          }
        })
      })
  }

  return trailMetadata
}

function isLocale(value: string | undefined): value is ValidLocale {
  return value !== undefined && Object.hasOwn(TRANSLATIONS, value)
}

export const createTrailList = (trails: Map<string, TrailInfo>) => {
  const trail = document.querySelector<HTMLUListElement>('#trail-list')
  const total = document.querySelector<HTMLDivElement>('.curius-trail')
  if (!trail || !total) return

  const limits = Number(total.dataset.limits ?? 5)
  const numTrails = Number(total.dataset.numTrails ?? 4)
  const locale = isLocale(total.dataset.locale) ? total.dataset.locale : defaultTranslation

  trail.replaceChildren()
  for (const [trail_name, { trail: Trail, links: linksMap }] of Array.from(trails.entries()).slice(
    0,
    numTrails,
  )) {
    const links = Array.from(linksMap.values())
    const remaining = Math.max(0, links.length - limits)
    trail.appendChild(createTrailEl(trail_name, links.slice(0, limits), Trail, remaining, locale))
  }
}

function createTrailEl(
  trail_name: string,
  trails: Link[],
  info: Trail,
  remaining: number,
  locale: ValidLocale,
): HTMLLIElement {
  const container = document.createElement('li')
  container.classList.add('trails-li')

  const headers = document.createElement('div')
  headers.classList.add('curius-trail-header')
  const title = document.createElement('span')
  title.className = 'trail-title'
  title.textContent = trail_name
  const description = document.createElement('span')
  description.className = 'trail-description'
  description.textContent = info.description ?? ''
  headers.append(title, description)

  const trailLink = `${CURIUS_HOST}/trail/${encodeURIComponent(info.slug)}`

  const links = document.createElement('ul')
  links.classList.add('trail-ul')
  links.append(
    ...trails.map(link => {
      const el = createTitle({ Link: link, elementType: 'li' })

      el.addEventListener(
        'click',
        event => {
          if (!(event instanceof MouseEvent)) return
          if (event.defaultPrevented || !isCuriusPrimaryClick(event)) return
          if (event.target instanceof Element && event.target.closest('a, button')) return
          event.preventDefault()
          activateCuriusLink(
            link,
            el.querySelector<HTMLAnchorElement>('.curius-item-link > a') ?? el,
            event.shiftKey,
          )
        },
        { signal: currentNavSignal() },
      )

      return el
    }),
  )

  const seeMore = document.createElement('li')
  seeMore.classList.add('see-more')
  const moreLink = document.createElement('a')
  moreLink.href = trailLink
  moreLink.target = '_blank'
  moreLink.rel = 'noopener noreferrer'
  moreLink.textContent =
    remaining > 0
      ? i18n(locale).components.recentNotes.seeRemainingMore({ remaining })
      : 'Voir de plus →'
  seeMore.appendChild(moreLink)
  links.appendChild(seeMore)

  container.append(headers, links)

  return container
}

export async function fetchTrails() {
  try {
    const resp = await fetch('/api/curius?query=trails', fetchLinksHeaders)
    if (!resp.ok) {
      throw new Error('Failed to get trails from curius')
    }
    const data: CuriusResponse = await resp.json()
    if (data === undefined || data.trails === undefined) {
      throw new Error('No trails data')
    }
    return data.trails
  } catch (err) {
    console.error(err)
  }
}
