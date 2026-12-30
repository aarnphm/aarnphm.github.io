import type { Budget } from '../budget'
import type { Self } from '../chat/commands'
import type { Store } from '../chat/store'
import type { AgentEnv } from '../env'
import type { InstagramClient } from '../instagram/client'
import type { Part } from '../instagram/outbox'
import type { Memory } from '../memory'
import type { Clock } from '../text'
import { nicknameTool, queryTool, searchTool } from '../chat/tools'
import { Gemini } from '../gemini'
import { toolbox } from '../tool'
import { formulaTool } from './formula'
import { linksIn, tidyLinks } from './links'
import { buildInput, MAX_PART, toParts } from './message'
import { Opener } from './opener'
import { systemPrompt } from './prompt'
import { namePages, type Receipt, sourceList } from './sources'

export type Deps = { env: AgentEnv; store: Store; budget: Budget; memory: Memory; at: Clock }
export type Request = {
  self: Self
  members: Set<string>
  asker: string
  text: string
  /** The wording was changed after it was sent. */
  edited: boolean
  quoted: { id: string; sender: string; text: string } | undefined
  /** The chat is read as it was then. */
  until: number
  /** A dry run may not change notes or names. */
  dry: boolean
}

/** Works out the answer to one request, as the messages to send. */
export async function think(deps: Deps, instagram: InstagramClient, request: Request) {
  const { env, store, budget, memory, at } = deps
  const { self, asker, quoted, dry } = request
  const gemini = new Gemini(env, budget)
  const log = store.chatLog(request.until, self)
  const asked = [...linksIn(request.text), ...linksIn(quoted?.text ?? '')]
  const opener = new Opener({ env, store, budget, gemini, instagram, log }, asked)
  const picture: Part[] = []
  const tools = [
    searchTool(log),
    queryTool(store, request.until),
    memory.zoomTool(log),
    ...opener.tools(),
    formulaTool(env.BROWSER, picture),
    ...(dry
      ? []
      : [
          ...memory.noteTools(log.name(asker)),
          memory.people.tool(asker),
          nicknameTool(store, asker),
        ]),
  ]
  const { text, citations, searches, turns, lookups, timings } = await gemini.converse({
    system: systemPrompt(self.username, store.prompt(), memory.voice()),
    input: buildInput({
      log,
      members: request.members,
      self,
      asker,
      request: request.text,
      edited: request.edited,
      quoted: quoted && { ...quoted, media: store.mediaId(quoted.id) },
      summary: memory.summary(),
      notes: memory.notesCsv(),
      about: memory.people.csv(),
      reference: memory.reference.text(),
      at,
    }),
    tools: toolbox(tools, env.WEB_SEARCH === 'on'),
  })
  const naming = namePages(citations)
  // The names take seconds, so the answer waits for them only when it has a link to check.
  const pages = linksIn(text).length ? await naming : []
  const known = [...opener.links(), ...pages.map(page => page.url).filter(Boolean)]
  const said = tidyLinks(text, known) || "Gemini didn't return any text for that one."
  const parts: Part[] = [...toParts(said).map(part => ({ text: part })), ...picture]
  /** The message that follows the answer, and what is kept about it. */
  const sources = async (): Promise<{ list: string; receipt: Receipt } | null> => {
    const shown = [...(await naming), ...opener.sources]
    const list = sourceList(shown, MAX_PART)
    return list ? { list, receipt: { searches, results: citations, shown } } : null
  }
  return { parts, sources, turns, lookups, timings, spent: gemini.spent }
}
