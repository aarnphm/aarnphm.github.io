import type { ChatLog } from './chat-log'
import type { AgentEnv } from './env'
import type { InstagramClient } from './instagram'
import type { Memory } from './memory'
import type { Part } from './outbox'
import type { Store } from './store'
import type { Tree } from './tree'
import { ReadError } from './body'
import { type Self } from './commands'
import { drawFormula } from './formula'
import { converse, type Usage } from './gemini'
import { cleanLink, linkKey, linksIn, type Source, sourceList, tidyLinks } from './links'
import { type Page, showPage } from './page'
import { systemPrompt } from './prompt'
import { Reader } from './reader'
import { buildInput, MAX_PART, toParts } from './reply'
import { toolbox } from './tools'

/** Opening things costs money and Instagram requests, so one answer gets only a few. */
const MAX_OPENED = 6
const MAX_DRAWN = 5

export type Request = {
  self: Self
  members: Set<string>
  asker: string
  text: string
  quoted: { id: string; sender: string; text: string } | undefined
  /** Null when nothing may change, as in a dry run. */
  rename: ((nickname: string) => string) | null
}

/** Answers one request: lets the model look things up, then adds the sources it used. */
export async function answer(
  deps: {
    env: AgentEnv
    store: Store
    memory: Memory
    tree: Tree
    log: ChatLog
    instagram: InstagramClient
    at: (ts: number) => string
    affordable: () => boolean
    charge: (usage: Usage) => void
  },
  request: Request,
) {
  const { env, store, memory, tree, log, instagram, at, affordable, charge } = deps
  const { self, members, asker, quoted, rename } = request
  const reader = new Reader(env, instagram, charge)
  const asked = [...linksIn(request.text), ...linksIn(quoted?.text ?? '')]
  const posted = new Map([...log.links(), ...asked].map(url => [linkKey(url), url]))
  const pages = new Map<string, Promise<Page>>()
  const pageLinks: string[] = []
  const pageSources: Source[] = []
  let opened = 0
  let picture: Part | null = null
  let drawn = 0

  const countOpened = () => {
    if (!affordable()) throw new ReadError("today's budget is used up")
    if (++opened > MAX_OPENED) {
      throw new ReadError(`only ${MAX_OPENED} things can be opened per answer`)
    }
  }
  const openPage = async (link: string, find: string[]) => {
    countOpened()
    const page = await reader.page(link, find)
    const host = new URL(link).host.replace(/^www\./, '')
    const title = page.title ? `${page.title} (${host})` : host
    if (!asked.includes(link)) pageSources.push({ title, url: cleanLink(link) })
    pageLinks.push(...page.links)
    return page
  }
  const report = async (read: () => Promise<string>) => {
    try {
      return await read()
    } catch (error) {
      if (error instanceof ReadError) return `Error: ${error.message}.`
      throw error
    }
  }

  const tools = toolbox(log, {
    web: env.WEB_SEARCH === 'on',
    rename,
    zoom: line => tree.zoom(line, log),
    readMemory: name => memory.read(name),
    changeMemory: rename && {
      // What the group sounds like is learned from everyone. For orders there is "system:".
      save: (name, about, text) =>
        name === 'voice'
          ? 'Error: that note is written from the whole chat. They can set how you talk with "system: ...".'
          : memory.save(name, about, text, log.name(asker)),
      forget: name => memory.forget(name),
    },
    showFormula: (latex, plain) =>
      report(async () => {
        if (!latex || !plain) throw new ReadError('latex and plain are both needed')
        if (++drawn > MAX_DRAWN) throw new ReadError('no more tries, so write it as plain text')
        const image = await drawFormula(env.BROWSER, latex)
        picture = { text: plain.slice(0, MAX_PART), image }
        return 'Done. The picture will follow your message. Only the last one you draw is sent.'
      }),
    openLink: (url, view) =>
      report(async () => {
        const link = posted.get(linkKey(url))
        if (!link) throw new ReadError('only links that someone posted in the chat can be opened')
        // Reading on in a page that is already open is free.
        const page = pages.get(link) ?? openPage(link, view.find)
        pages.set(link, page)
        return showPage(await page, link, view)
      }),
    viewMedia: (id, question) =>
      report(async () => {
        const media = store.media(id)
        if (!media)
          throw new ReadError('that message has no photo, video or post that can be opened')
        if (!question && media.seen) return media.seen
        countOpened()
        const text = await reader.media(media, question)
        // The general description is kept, so it is free next time and search_chat can find it.
        if (!question) store.saveSeen(id, text)
        return text
      }),
  })

  const outcome = await converse(
    env,
    {
      system: systemPrompt(self.username, store.prompt(), memory.voice()),
      input: buildInput({
        log,
        members,
        self,
        asker,
        request: request.text,
        quoted: quoted && { ...quoted, media: store.mediaId(quoted.id) },
        memories: memory.index(),
        chat: tree.view(),
        at,
      }),
      tools,
    },
    usage => {
      charge(usage)
      return affordable()
    },
  )
  const sources = [...outcome.citations, ...pageSources]
  const known = [...posted.values(), ...sources.map(source => source.url), ...pageLinks]
  const text = tidyLinks(outcome.text, known) || "Gemini didn't return any text for that one."
  const list = sourceList(sources, outcome.citations.length ? outcome.searches : [], MAX_PART)
  const parts: Part[] = toParts(text).map(part => ({ text: part }))
  if (picture) parts.push(picture)
  if (list) parts.push({ text: list })
  return { ...outcome, parts }
}
