import type { Job } from '../chat/store'
import type { InstagramClient } from '../instagram/client'
import type { Thread } from '../instagram/data'
import type { Live } from '../instagram/live'
import type { Outbox } from '../instagram/outbox'
import { helpText, parseCommand, type Self } from '../chat/commands'
import { GeminiError } from '../gemini'
import { toParts } from './message'
import { Receipts } from './sources'
import { type Deps, type Request, think } from './think'

const MAX_ATTEMPTS = 5
const GAVE_UP = "I couldn't finish that one. Try asking it differently."
/** An alarm may run for 15 minutes, so later questions wait for the next one. */
const MAX_ANSWERING_MS = 5 * 60_000
const USER_ANSWERS = 8
const USER_WINDOW_MS = 10 * 60_000

/** Deals with every message that addresses the bot: commands, limits, retries and answers. */
export class Answers {
  readonly receipts: Receipts

  constructor(
    private deps: Deps,
    private outbox: Outbox,
    private live: Live,
    sql: SqlStorage,
  ) {
    this.receipts = new Receipts(sql)
  }

  /** Sends what is owed, then answers what is waiting. */
  async run(instagram: InstagramClient, thread: Thread, self: Self) {
    await this.outbox.flush(instagram, thread)
    const began = Date.now()
    for (const job of this.deps.store.waitingJobs()) {
      if (job.next_at > Date.now()) continue
      if (Date.now() - began > MAX_ANSWERING_MS) break
      const sources = await this.answer(job, instagram, thread, self)
      await this.outbox.flush(instagram, thread)
      const found = await sources?.()
      if (!found) continue
      this.receipts.save(job.message_id, found.receipt)
      this.outbox.add(job.message_id, { text: found.list })
      await this.outbox.flush(instagram, thread)
    }
  }

  /** Saves the reply. Returns how to get the sources that follow it, if there may be any. */
  private async answer(job: Job, instagram: InstagramClient, thread: Thread, self: Self) {
    const { store, budget, env } = this.deps
    const message = store.message(job.message_id)
    if (!message) return store.closeJob(job.message_id, 'dropped')
    const { sender } = message
    const reply = (text: string) =>
      this.outbox.reply(
        job.message_id,
        toParts(text).map(part => ({ text: part })),
      )
    const command = parseCommand(message.text, self.username)
    if (command.kind !== 'ask') {
      return reply(this.obey(command, store.names().get(sender) ?? 'someone', self))
    }
    if (store.answersSince(sender, Date.now() - USER_WINDOW_MS) >= USER_ANSWERS) {
      return store.closeJob(job.message_id, 'dropped')
    }
    if (!budget.left()) return reply("I've used up today's Gemini budget. Try me tomorrow.")
    if (job.attempts >= MAX_ATTEMPTS) return reply(GAVE_UP)
    // Counted before it starts, so a question that crashes the bot cannot hold up the others.
    store.retryJob(job.message_id, Date.now() + Number(env.POLL_ACTIVE_MS) * 2 ** job.attempts)
    try {
      const request = {
        self,
        members: new Set(thread.users.map(user => user.fbid)),
        asker: sender,
        text: command.text,
        edited: !!message.edited,
        quoted: message.reply_to ? store.message(message.reply_to) : undefined,
        until: message.ts,
        dry: false,
      }
      const { parts, sources } = await this.live.typing(thread.shortId, () =>
        this.think(instagram, request),
      )
      this.outbox.reply(job.message_id, parts)
      return sources
    } catch (error) {
      const known = error instanceof GeminiError
      const message = error instanceof Error ? error.message : String(error)
      console.warn(`answer attempt ${job.attempts + 1} failed: ${message}`)
      store.set('answerError', { message, at: Date.now() })
      if ((!known || error.retryable) && job.attempts + 1 < MAX_ATTEMPTS) return
      reply(known ? "Gemini isn't answering right now. Ask me again in a few minutes." : GAVE_UP)
    }
  }

  /** The commands that need no model, so they are free. */
  private obey(
    command: Exclude<ReturnType<typeof parseCommand>, { kind: 'ask' }>,
    asker: string,
    self: Self,
  ) {
    const { store, memory, budget, at } = this.deps
    switch (command.kind) {
      case 'set-prompt':
        store.setPrompt(command.prompt, asker)
        return `Group prompt set by ${asker}. "system?" shows it, "reset" clears it.`
      case 'reset-prompt':
        store.setPrompt('', asker)
        return 'Group prompt cleared. Back to my default.'
      case 'show-prompt': {
        const prompt = store.prompt()
        return prompt
          ? `Set by ${prompt.set_by} at ${at(prompt.set_at)}:\n${prompt.text}`
          : 'No group prompt yet. Set one with "system: ..."'
      }
      case 'show-help':
        return helpText(self.username)
      case 'show-memory':
        return memory.report()
      case 'show-usage':
        return budget.report(store.names())
    }
  }

  /** Answers as someone in the chat without posting anything or changing anything. */
  async dryRun(instagram: InstagramClient, username: string, text: string) {
    const { store, budget } = this.deps
    const self = store.get('self')
    const people = store.people()
    const asker = people.find(person => person.username === username)
    if (!self || !asker) return { error: `no saved person has the username "${username}"` }
    if (!budget.left()) return { error: "today's Gemini budget is used up" }
    try {
      const { parts, sources, ...details } = await this.think(instagram, {
        self,
        members: new Set(people.filter(p => !p.fbid.startsWith('export:')).map(p => p.fbid)),
        asker: asker.fbid,
        text,
        edited: false,
        quoted: undefined,
        until: Date.now(),
        dry: true,
      })
      const pictures = []
      for (const { text, image } of parts) {
        if (!image) continue
        // An upload is not visible to anyone, and shows whether Instagram takes the picture.
        const uploaded = await instagram
          .upload(image, String(Date.now()))
          .then(() => true)
          .catch(String)
        pictures.push({ text, uploaded, png: new Uint8Array(image).toBase64() })
      }
      const texts = parts.filter(part => !part.image).map(part => part.text)
      const found = await sources()
      if (found) texts.push(found.list)
      return { parts: texts, pictures, receipt: found?.receipt ?? null, ...details }
    } catch (error) {
      if (error instanceof GeminiError) return { error: `Gemini: ${error.message}` }
      throw error
    }
  }

  private async think(instagram: InstagramClient, request: Request) {
    const began = Date.now()
    const { parts, sources, turns, lookups, timings, spent } = await think(
      this.deps,
      instagram,
      request,
    )
    this.deps.budget.countAnswer(request.dry ? 'dry run' : request.asker, spent.usd)
    const details = { at: began, ms: Date.now() - began, turns, timings, ...spent, lookups }
    this.deps.store.set('lastAnswer', details)
    return { parts, sources, ...details }
  }
}
