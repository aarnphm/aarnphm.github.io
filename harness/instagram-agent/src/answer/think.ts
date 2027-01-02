import type { AnswerPurpose, Budget, Variant } from '../budget'
import type { Self } from '../chat/commands'
import type { Persona } from '../chat/personas'
import type { Store } from '../chat/store'
import type { AgentEnv } from '../env'
import type { InstagramClient } from '../instagram/client'
import type { Part } from '../instagram/outbox'
import type { Memory } from '../memory'
import type { Clock } from '../text'
import type { Primers } from './primer'
import { nicknameTool, queryTool, searchTool } from '../chat/tools'
import { Gemini } from '../gemini'
import { type Tool, toolbox } from '../tool'
import { formulaTool } from './formula'
import { linksIn, tidyLinks } from './links'
import { buildInput, MAX_PART, toParts } from './message'
import { Opener } from './opener'
import { systemPrompt } from './prompt'
import { namePages, type Receipt, sourceList } from './sources'
import { isUltra, withoutUltra } from './ultra'

export type Deps = {
  env: AgentEnv
  store: Store
  budget: Budget
  memory: Memory
  primers: Primers
  at: Clock
}
export type Request = {
  self: Self
  persona: Persona | undefined
  members: Set<string>
  asker: string
  text: string
  /** The wording was changed after it was sent. */
  edited: boolean
  /** Nobody tagged the bot, so it may decide to say nothing. */
  quiet: boolean
  quoted: { id: string; sender: string; text: string } | undefined
  /** The chat is read as it was then. */
  until: number
  /** Scheduled tasks as CSV, and the tools that set them. */
  tasks: string
  tools: Tool[]
  purpose: AnswerPurpose
  variant: Variant
  onStart?: () => Promise<void>
}

/** Works out the answer to one request, as the messages to send. */
export async function think(deps: Deps, instagram: InstagramClient, request: Request) {
  const { env, store, budget, memory, at } = deps
  const { self, asker, quoted, purpose } = request
  const gemini = new Gemini(env, budget, request.persona)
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
    ...(purpose !== 'answer'
      ? []
      : [
          ...memory.noteTools(log.name(asker)),
          memory.people.tool(asker),
          nicknameTool(store, asker),
          ...request.tools,
        ]),
  ]
  const box = toolbox(tools, env.WEB_SEARCH === 'on')
  const system = systemPrompt(self, store.prompt(), memory.voice(), request.persona)
  const ultra = isUltra(request.text)
  // Rare kinds of requests have their own prompt, and a primer pays off from the second question.
  const wanted = request.variant === 'primed' && !ultra && purpose !== 'scheduled'
  const primer = wanted ? await deps.primers.open(gemini, { system, tools: box.definitions }) : null
  const variant = primer || request.variant !== 'primed' ? request.variant : 'compact'
  const { text, citations, searches, turns, lookups, timings } = await gemini.converse({
    purpose,
    variant,
    onStart: request.onStart,
    system,
    before: primer?.steps ?? [],
    input: buildInput({
      variant,
      log,
      members: request.members,
      self,
      asker,
      request: withoutUltra(request.text),
      edited: request.edited,
      quiet: request.quiet,
      quoted: quoted && { ...quoted, media: store.mediaId(quoted.id) },
      summary: primer ? primer.newer : memory.summary(variant),
      primed: !!primer,
      notes: memory.notesCsv(),
      tasks: request.tasks,
      about: memory.people.csv(),
      reference: memory.reference.text(),
      at,
    }),
    tools: box,
    ultra,
  })
  // How the prompt lets it stay quiet. No parts means nothing is sent.
  if (/^\W*PASS\W*$/.test(text)) {
    const none = async () => null
    return { parts: [], sources: none, variant, turns, lookups, timings, spent: gemini.spent }
  }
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
  return { parts, sources, variant, turns, lookups, timings, spent: gemini.spent }
}
