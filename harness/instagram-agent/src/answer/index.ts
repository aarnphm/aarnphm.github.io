import type { Variant } from '../budget'
import type { Job } from '../chat/store'
import type { InstagramClient } from '../instagram/client'
import type { Thread } from '../instagram/data'
import type { Live } from '../instagram/live'
import type { Outbox } from '../instagram/outbox'
import { called, DEFAULT_NAME, helpText, mentions, parseCommand, type Self } from '../chat/commands'
import { Personas } from '../chat/personas'
import { record, warn } from '../events'
import { Gemini, GeminiError } from '../gemini'
import { toParts } from './message'
import { Reactions } from './reactions'
import { Receipts } from './sources'
import { Tasks } from './tasks'
import { type Deps, type Request, think } from './think'
import { isUltra, quip } from './ultra'

const MAX_ATTEMPTS = 5
const GAVE_UP = "I couldn't finish that one. Try asking it differently."
/** An alarm may run for 15 minutes, so later questions wait for the next one. */
const MAX_ANSWERING_MS = 5 * 60_000
const USER_ANSWERS = 20
const USER_WINDOW_MS = 10 * 60_000

/** Deals with every message that addresses the bot: commands, limits, retries and answers. */
export class Answers {
  readonly receipts: Receipts
  readonly tasks: Tasks
  readonly personas: Personas
  private reactions: Reactions

  constructor(
    private deps: Deps,
    private outbox: Outbox,
    private live: Live,
    storage: DurableObjectStorage,
  ) {
    this.receipts = new Receipts(storage.sql)
    this.reactions = new Reactions(deps, storage.sql)
    this.personas = new Personas(storage, deps.env.GEMINI_MODEL)
    this.tasks = new Tasks(storage, deps.store, deps.at)
  }

  /** Sends what is owed, answers what is waiting, then reacts to messages that name the bot. */
  async run(instagram: InstagramClient, thread: Thread, self: Self) {
    this.tasks.queueDue()
    await this.outbox.flush(instagram, thread)
    await this.answerWaiting(instagram, thread, self)
    await this.reactions.run(instagram, thread, self)
  }

  private async answerWaiting(instagram: InstagramClient, thread: Thread, self: Self) {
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
  private async answer(job: Job, instagram: InstagramClient, thread: Thread, base: Self) {
    const { store, budget, env } = this.deps
    const task = this.tasks.request(job.message_id)
    const message = task ?? store.message(job.message_id)
    if (!message) return store.closeJob(job.message_id, 'dropped')
    const { sender } = message
    const above = message.reply_to ? store.thread(message.reply_to) : []
    const self = task ? base : called(message.text, above, base)
    const reply = (text: string) =>
      this.outbox.reply(
        job.message_id,
        toParts(text).map(part => ({ text: part })),
      )
    const name = store.names().get(sender) ?? 'someone'
    // A reminder has to arrive, so when Gemini cannot write it, the task itself is posted.
    const fail = (text: string) =>
      reply(task ? `It's time for this, set by ${name}: ${task.plain}` : text)
    const command = task
      ? { kind: 'ask' as const, text: task.text }
      : parseCommand(message.text, self)
    if (command.kind !== 'ask') return reply(this.obey(command, name, sender, self))
    const recent = Date.now() - USER_WINDOW_MS
    if (!task && store.questionsSince(sender, recent, 'done') >= USER_ANSWERS) {
      const told = store.questionsSince(sender, recent, 'dropped') > 0
      store.closeJob(job.message_id, 'dropped')
      record('skipped', {}, job.message_id)
      // Silence looks like a slow or broken bot.
      if (!told)
        await instagram
          .react(thread.id, job.message_id, '⏳')
          .catch(error => warn('no reaction:', error))
      return
    }
    if (!budget.left()) return fail("I've used up today's Gemini budget. Try me tomorrow.")
    if (job.attempts >= MAX_ATTEMPTS) return fail(GAVE_UP)
    // Counted before it starts, so a question that crashes the bot cannot hold up the others.
    store.retryJob(job.message_id, Date.now() + Number(env.POLL_ACTIVE_MS) * 2 ** job.attempts)
    if (!task) this.tasks.dropFrom(job.message_id)
    try {
      const request: Request = {
        self,
        members: new Set(thread.users.map(user => user.fbid)),
        asker: sender,
        text: command.text,
        persona: this.personas.find(self.name),
        edited: !!message.edited,
        quiet: !task && !mentions(message.text, self),
        quoted: message.reply_to ? store.message(message.reply_to) : undefined,
        until: message.ts,
        tasks: this.tasks.csv(),
        tools: [...this.tasks.tools(sender, job.message_id), this.reactions.tool()],
        purpose: task ? 'scheduled' : 'answer',
        variant: 'full',
      }
      record('thinking', { task: !!task, attempt: job.attempts + 1 }, job.message_id)
      const { parts, sources, ms, turns, usd } = await this.live.typing(
        thread.shortId,
        async () => {
          const answer = this.think(instagram, request, sender)
          // Only the first attempt says so.
          if (!task && !job.attempts && isUltra(command.text)) {
            const line = await quip(new Gemini(env, budget), self.name, command.text)
            await this.outbox.sendNow(instagram, thread, job.message_id, line)
          }
          return answer
        },
      )
      this.outbox.reply(job.message_id, parts)
      record(
        parts.length ? 'answer' : 'passed',
        { as: self.name, total: Date.now() - message.ts, ms, turns, usd },
        job.message_id,
      )
      return sources
    } catch (error) {
      const known = error instanceof GeminiError
      const message = error instanceof Error ? error.message : String(error)
      warn(`answer attempt ${job.attempts + 1} failed:`, message)
      store.set('answerError', { message, at: Date.now() })
      if ((!known || error.retryable) && job.attempts + 1 < MAX_ATTEMPTS) return
      fail(known ? "Gemini isn't answering right now. Ask me again in a few minutes." : GAVE_UP)
    }
  }

  /** The commands that need no model, so they are free. */
  private obey(
    command: Exclude<ReturnType<typeof parseCommand>, { kind: 'ask' }>,
    asker: string,
    sender: string,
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
        return helpText(self)
      case 'show-memory':
        return memory.report()
      case 'show-usage':
        return budget.report(store.names())
      case 'show-persona':
        return `Say a name to pick who answers: ${self.names.join(', ')}.`
      case 'set-persona':
        if (!this.isOwner(sender)) return `Only ${this.deps.env.OWNER} can switch my personality.`
        return (
          this.become(command.name, self) ?? `Done. I'm ${command.name} when nobody says a name.`
        )
      case 'show-tasks':
        return this.tasks.report()
    }
  }

  private isOwner(sender: string) {
    const person = this.deps.store.people().find(({ fbid }) => fbid === sender)
    return !!person && person.username === this.deps.env.OWNER
  }

  /**
   * Switches who answers when nobody says a name, and returns what is wrong if it cannot. The name is kept as the bot's
   * nickname, so every table shows it, and the personality is whichever one has that name.
   */
  become(wanted: string, { fbid }: Self) {
    const isDefault = wanted.trim().toLowerCase() === DEFAULT_NAME.toLowerCase()
    const persona = this.personas.find(wanted)
    if (!isDefault && !persona) return `There is no personality called ${wanted}.`
    const name = isDefault ? DEFAULT_NAME : persona!.name
    if (!this.deps.store.saveNickname(fbid, isDefault ? '' : name)) {
      return `Someone here is already called ${name}.`
    }
    record('persona', { name })
    return null
  }

  /** Answers as someone in the chat without posting anything or changing anything. */
  async dryRun(instagram: InstagramClient, username: string, text: string, variant: Variant) {
    const { store, budget } = this.deps
    const base = store.get('self')
    const people = store.people()
    const asker = people.find(person => person.username === username)
    if (!base || !asker) return { error: `no saved person has the username "${username}"` }
    if (!budget.left()) return { error: "today's Gemini budget is used up" }
    const self = called(text, [], base)
    try {
      const { parts, sources, ...details } = await this.think(
        instagram,
        {
          self,
          members: new Set(people.filter(p => !p.fbid.startsWith('export:')).map(p => p.fbid)),
          asker: asker.fbid,
          text,
          persona: this.personas.find(self.name),
          edited: false,
          quiet: false,
          quoted: undefined,
          until: Date.now(),
          tasks: this.tasks.csv(),
          tools: [],
          purpose: 'dry-run',
          variant,
        },
        'dry run',
      )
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
      return { as: self.name, parts: texts, pictures, receipt: found?.receipt ?? null, ...details }
    } catch (error) {
      if (error instanceof GeminiError) return { error: `Gemini: ${error.message}` }
      throw error
    }
  }

  private async think(instagram: InstagramClient, request: Request, payer: string) {
    const began = Date.now()
    const { parts, sources, turns, lookups, timings, spent } = await think(
      this.deps,
      instagram,
      request,
    )
    this.deps.budget.countAnswer(payer, spent.usd)
    const details = {
      purpose: request.purpose,
      variant: request.variant,
      at: began,
      ms: Date.now() - began,
      turns,
      timings,
      ...spent,
      lookups,
    }
    this.deps.store.set('lastAnswer', details)
    return { parts, sources, ...details }
  }
}
