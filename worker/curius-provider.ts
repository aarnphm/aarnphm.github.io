import { z } from 'zod'
import type { Following, Link, Trail, User } from '../quartz/types/curius'
import { CURIUS_FEED_USER_ID, type CuriusSavedLink } from '../quartz/util/curius-feed'

const userId = String(CURIUS_FEED_USER_ID)
const handle = 'aaron-pham'
const envelope = z.tuple([z.object({ result: z.object({ data: z.unknown() }) })])

async function query(
  procedure: string,
  input: Record<string, unknown>,
  fetcher: typeof fetch = fetch,
  signal = AbortSignal.timeout(10_000),
) {
  const url = new URL(`https://curius.app/trpc/${procedure}`)
  url.searchParams.set('batch', '1')
  url.searchParams.set('input', JSON.stringify({ 0: input }))
  const response = await fetcher(url, {
    headers: { Accept: 'application/json' },
    redirect: 'manual',
    signal,
  })
  if (!response.ok) throw new Error(`Curius ${procedure} returned HTTP ${response.status}`)
  return envelope.parse(await response.json())[0].result.data
}

const id = z.int().positive()
const date = z.iso.datetime({ offset: true })
const source = z.object({
  id,
  url: z.url({ protocol: /^https?$/ }),
  title: z.string().nullable(),
  snippet: z.string().nullish(),
})
const tag = z.object({ id, name: z.string(), slug: z.string() })
const highlights = z.array(z.object({ id, text: z.string() }))
const bookmark = z.object({
  link: source,
  createdAt: date,
  isFavorite: z.boolean(),
  isToRead: z.boolean(),
  tags: z.array(tag),
  highlights,
})
const bookmarks = z.object({
  bookmarks: z.array(bookmark),
  nextCursor: z.string().min(1).nullish(),
})

function searchLink(link: z.infer<typeof source>) {
  // Search, previews and Arena refer to the link, not the per-user bookmark ID.
  return { id: link.id, link: link.url, title: link.title || link.url, snippet: link.snippet ?? '' }
}

export async function fetchCuriusSearch() {
  const result = await query('bookmark.listAllForSearch', { userId })
  return z.array(source).parse(result).map(searchLink)
}

export async function fetchCuriusPage(page: number) {
  const result = await query('bookmark.listByHandle', { userId, page, limit: 30, filter: 'all' })
  const data = bookmarks.parse(result)
  const links: Link[] = data.bookmarks.map(saved => ({
    ...searchLink(saved.link),
    createdDate: saved.createdAt,
    favorite: saved.isFavorite,
    toRead: saved.isToRead,
    createdBy: CURIUS_FEED_USER_ID,
    topics: saved.tags.map(({ id, name, slug }) => ({ id, topic: name, slug, public: true })),
    highlights: saved.highlights.map(({ id, text }) => ({
      id,
      highlight: text,
      linkId: saved.link.id,
    })),
    trails: [],
    comments: [],
    mentions: [],
  }))
  return { links, page, hasMore: Boolean(data.nextCursor) }
}

export async function fetchCuriusArchive(
  fetcher: typeof fetch = fetch,
): Promise<CuriusSavedLink[]> {
  const signal = AbortSignal.timeout(18_000)
  const links = new Map<number, CuriusSavedLink>()
  // Curius excludes To Read from "all". Only the paginated lists carry dates and Later state.
  for (const filter of ['all', 'toRead']) {
    const seen = new Set<string>()
    let cursor: string | undefined
    for (;;) {
      const result = await query(
        'bookmark.listByHandle',
        { userId, filter, limit: 100, cursor },
        fetcher,
        signal,
      )
      const { bookmarks: rows, nextCursor } = bookmarks.parse(result)
      if (!rows.length && (cursor || nextCursor)) throw new Error('Incomplete Curius archive')
      for (const { link, createdAt, isToRead } of rows) {
        links.set(link.id, {
          id: link.id,
          link: link.url,
          title: link.title,
          snippet: link.snippet || undefined,
          createdDate: createdAt,
          toRead: isToRead,
        })
      }
      if (!nextCursor) break
      if (seen.has(nextCursor)) throw new Error('Repeated Curius archive cursor')
      seen.add(nextCursor)
      cursor = nextCursor
    }
  }
  return [...links.values()].sort((a, b) =>
    (b.createdDate ?? '').localeCompare(a.createdDate ?? ''),
  )
}

const trail = z.object({
  trailName: z.string(),
  hash: z.string(),
  slug: z.string().nullish(),
  description: z.string().nullish(),
})
const trailEntry = z.object({
  source: z.object({ link_id: id }),
  link: source.omit({ id: true }).nullable(),
  highlights,
})

export async function fetchCuriusTrails(): Promise<Trail[]> {
  const data = await query('trail.list', { handle })
  const { trails } = z.object({ trails: z.array(trail) }).parse(data)
  return trails.map(({ trailName, hash, slug, description }) => ({
    trailName,
    hash,
    slug: slug || hash,
    description: description ?? '',
  }))
}

export async function fetchCuriusTrail(hash: string, page: number) {
  // trail.get returns the whole trail. Deleted pages have a null link.
  const links: Link[] = []
  if (page === 0) {
    const data = await query('trail.get', { hash })
    const entries = z.object({ links: z.array(trailEntry) }).parse(data)
    for (const { source, link, highlights } of entries.links) {
      if (!link) continue
      const linkId = source.link_id
      links.push({
        ...searchLink({ ...link, id: linkId }),
        highlights: highlights.map(({ id, text }) => ({ id, highlight: text, linkId })),
        topics: [],
        trails: [],
        comments: [],
        mentions: [],
        favorite: false,
        toRead: false,
      })
    }
  }
  return { links, page, hasMore: false }
}

const account = z.object({ id: z.string(), name: z.string(), handle: z.string() })
const profile = account.extend({
  createdAt: date,
  followerCount: z.int(),
  bookmarkCount: z.int(),
  twitterHandle: z.string().nullish(),
  githubHandle: z.string().nullish(),
  websiteUrl: z.string().nullish(),
})

function identity(user: z.infer<typeof account>) {
  const [firstName, ...rest] = user.name.split(' ')
  return { id: user.id, userLink: user.handle, firstName, lastName: rest.join(' ') }
}

export async function fetchCuriusUser(): Promise<User> {
  const user = profile.parse(await query('user.getByHandle', { handle }))
  return {
    ...identity(user),
    createdDate: user.createdAt,
    numFollowers: user.followerCount,
    bookmarkCount: user.bookmarkCount,
    twitter: user.twitterHandle,
    github: user.githubHandle,
    website: user.websiteUrl,
  }
}

const activity = z.object({ user: account, link: source, createdAt: date, activityAt: date })

export async function fetchCuriusFollowing(): Promise<Following[]> {
  const result = await query('user.getFollowingActivity', { userId, limit: 50 })
  return z
    .array(activity)
    .parse(result)
    .filter(item => item.user.id !== userId)
    .map(({ user, link, createdAt, activityAt }) => ({
      user: identity(user),
      link: { ...searchLink(link), createdDate: createdAt, modifiedDate: activityAt },
    }))
}
