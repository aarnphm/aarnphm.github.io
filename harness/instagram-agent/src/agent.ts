import { DurableObject } from 'cloudflare:workers'
import type { AgentEnv } from './env'
import type { ChatMessage, Thread } from './instagram-data'
import { answer, type Request } from './answer'
import { Background } from './background'
import { ChatLog } from './chat-log'
import { isAddressed, parseCommand, type Self } from './commands'
import { GeminiError } from './gemini'
import { HaltError, InstagramClient, parseCookies, RateLimitError, type Session } from './instagram'
import { Memory } from './memory'
import { cleanName } from './names'
import { Outbox } from './outbox'
import { clock, toParts } from './reply'
import { type ImportedMessage, type Job, Store } from './store'
import { Tree } from './tree'
import { usageReport } from './usage'

const MAX_ATTEMPTS = 5
const GAVE_UP = "I couldn't finish that one. Try asking it differently."
const MAX_GAP_PAGES = 25
/** An alarm may run for 15 minutes, so later questions wait for the next one. */
const MAX_ANSWERING_MS = 5 * 60_000
const USER_ANSWERS = 8
const USER_WINDOW_MS = 10 * 60_000
const ACTIVE_WINDOW_MS = 10 * 60_000
const MAX_BACKOFF_MS = 15 * 60_000
const RATE_LIMIT_BACKOFF_MS = 10 * 60_000

type State = { mode: 'running' | 'paused' | 'halted'; reason?: string; at: number }
type Backfill = { cursor: string | null; done: boolean }

async function fingerprint(value: string) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value))
  return btoa(String.fromCharCode(...new Uint8Array(digest)))
}

/** One group chat: polls it, keeps its log, and answers the messages that address the bot. */
export class ChatAgent extends DurableObject<AgentEnv> {
  private store: Store
  private outbox: Outbox
  private memory: Memory
  private tree: Tree
  private background: Background
  private at: (ts: number) => string
  private instagram: InstagramClient | null = null
  private awakeSince = Date.now()

  constructor(ctx: DurableObjectState, env: AgentEnv) {
    super(ctx, env)
    this.store = new Store(ctx.storage)
    this.at = clock(env.TIME_ZONE)
    this.outbox = new Outbox(ctx.storage, this.store)
    this.memory = new Memory(ctx.storage.sql, this.at)
    this.tree = new Tree(ctx.storage.sql, this.at)
    this.background = new Background(env, this.store, this.memory, this.tree, () => this.day())
  }

  /** Called by cron. New cookies clear a halt; a pause lasts until /resume. */
  async ensureRunning() {
    if (!this.env.INSTAGRAM_COOKIES || !this.env.INSTAGRAM_THREAD_ID) return
    const seed = await fingerprint(this.env.INSTAGRAM_COOKIES)
    if (this.store.get<string>('seed') !== seed) {
      const cookies = parseCookies(this.env.INSTAGRAM_COOKIES)
      this.store.set('session', { cookies, claim: '', tokens: null } satisfies Session)
      this.instagram = null
      this.store.set('seed', seed)
      if (this.state().mode === 'halted') this.setState('running')
    }
    if (this.state().mode !== 'running') return
    // Mentions from before the bot existed stay unanswered.
    if (this.store.get<number>('startedAt') === null) this.store.set('startedAt', Date.now())
    if ((await this.ctx.storage.getAlarm()) === null) await this.ctx.storage.setAlarm(Date.now())
  }

  override async alarm() {
    if (this.state().mode !== 'running') return
    let delay: number
    try {
      delay = await this.tick()
      this.store.set('failures', 0)
      this.store.delete('lastError')
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      console.error('tick failed:', message)
      if (error instanceof HaltError) return this.setState('halted', message)
      const failures = (this.store.get<number>('failures') ?? 0) + 1
      this.store.set('failures', failures)
      this.store.set('lastError', { message, at: Date.now() })
      const base = error instanceof RateLimitError ? RATE_LIMIT_BACKOFF_MS : this.active()
      delay = Math.min(base * 2 ** (failures - 1), MAX_BACKOFF_MS)
    }
    if (this.state().mode === 'running') await this.ctx.storage.setAlarm(Date.now() + delay)
  }

  /** Cloudflare swaps the code within 30 seconds of a deploy. This does it now, for new cookies. */
  restartIfOutdated(version: string) {
    if (version !== this.env.VERSION.id) this.ctx.abort('replaced by a newer version')
  }

  async status() {
    const day = this.day()
    return {
      ...this.state(),
      version: this.env.VERSION.id.slice(0, 8),
      awakeSince: this.awakeSince,
      secrets: {
        gemini: !!this.env.GEMINI_API_KEY,
        cookies: !!this.env.INSTAGRAM_COOKIES,
        thread: !!this.env.INSTAGRAM_THREAD_ID,
      },
      account: this.store.get<Self>('self')?.username ?? null,
      lastPoll: this.store.get<number>('lastPoll'),
      lastError: this.store.get('lastError'),
      lastAnswerError: this.store.get('answerError'),
      messages: this.store.count(),
      backfill: this.store.get<Backfill>('backfill')?.done ? 'done' : 'running',
      waiting: this.store.waitingJobs().length + this.outbox.waiting().length,
      prompt: this.store.prompt(),
      tree: this.tree.progress(),
      lastAnswer: this.store.get('lastAnswer'),
      today: { day, limitUsd: Number(this.env.DAILY_USD), ...this.store.spend(day) },
      stored: this.store.sizes(),
      nextPoll: await this.ctx.storage.getAlarm(),
    }
  }

  log(username: string | null) {
    return this.store.log(username)
  }

  users() {
    return this.store.users()
  }

  async pause() {
    this.setState('paused')
    await this.ctx.storage.deleteAlarm()
    return this.status()
  }

  async resume() {
    const session = this.store.get<Session>('session')
    if (session) this.store.set('session', { ...session, tokens: null } satisfies Session)
    this.instagram = null
    this.store.set('failures', 0)
    this.store.delete('lastError')
    await this.ctx.storage.deleteAlarm()
    this.setState('running')
    await this.ensureRunning()
    return this.status()
  }

  /** Shared, so a dry run and a poll cannot overwrite each other's new cookies. */
  private client() {
    if (this.instagram) return this.instagram
    const session = this.store.get<Session>('session')
    if (!session) throw new Error('no Instagram session')
    const origin = this.env.INSTAGRAM_ORIGIN ?? 'https://www.instagram.com'
    this.instagram = new InstagramClient(session, origin, next => this.store.set('session', next))
    return this.instagram
  }

  private async tick() {
    const instagram = this.client()
    const thread = await instagram.thread(this.env.INSTAGRAM_THREAD_ID ?? '')
    const self: Self = { fbid: thread.viewer.fbid, username: thread.viewer.username }
    this.store.set('self', self)
    this.store.putUsers([thread.viewer, ...thread.users])
    await this.ingest(instagram, thread, self)
    this.store.set('lastPoll', Date.now())

    await this.outbox.flush(instagram, thread)
    const began = Date.now()
    for (const job of this.store.waitingJobs()) {
      if (job.next_at > Date.now()) continue
      if (Date.now() - began > MAX_ANSWERING_MS) break
      await this.answer(job, instagram, thread, self)
      await this.outbox.flush(instagram, thread)
    }
    const backfilling = await this.backfill(instagram, thread.id)
    const newest = Math.max(0, ...thread.page.messages.map(message => message.ts))
    await this.background.run(self.username, newest, () => this.chatLog(Date.now(), self))
    return this.nextDelay(thread, backfilling)
  }

  /** Reads back to the last known message, so a burst longer than one page leaves no hole. */
  private async ingest(instagram: InstagramClient, thread: Thread, self: Self) {
    const messages = [...thread.page.messages]
    let { older } = thread.page
    // Rows from before attachments were saved are read once more, to add them.
    if (this.store.count() === 0 || this.store.get('filesSaved') !== 2) {
      this.store.set('filesSaved', 2)
      this.store.set('backfill', { cursor: older, done: older === null } satisfies Backfill)
    } else {
      for (let page = 0; older && page < MAX_GAP_PAGES; page++) {
        if (messages.some(message => this.store.has(message.id))) break
        const next = await instagram.olderMessages(thread.id, older)
        messages.push(...next.messages)
        older = next.older
      }
    }
    const startedAt = this.store.get<number>('startedAt') ?? Date.now()
    this.store.ingest(
      messages,
      (message: ChatMessage) => message.ts >= startedAt && this.addressed(message, self),
      true,
    )
  }

  private addressed(message: ChatMessage, self: Self) {
    const quoted = message.replyTo ? this.store.message(message.replyTo) : undefined
    return isAddressed(
      { ...message, replyToSender: message.replyToSender ?? quoted?.sender ?? null },
      self,
    )
  }

  private async backfill(instagram: InstagramClient, threadId: string) {
    const state = this.store.get<Backfill>('backfill')
    if (!state || state.done || !state.cursor) return false
    const page = await instagram.olderMessages(threadId, state.cursor)
    this.store.ingest(page.messages, () => false, false)
    const done = page.older === null || this.store.countRead() >= Number(this.env.BACKFILL_LIMIT)
    this.store.set('backfill', { cursor: page.older, done } satisfies Backfill)
    return !done
  }

  private async answer(job: Job, instagram: InstagramClient, thread: Thread, self: Self) {
    const message = this.store.message(job.message_id)
    if (!message) return this.store.closeJob(job.message_id, 'dropped')
    const names = this.store.names()
    const asker = names.get(message.sender) ?? 'someone'
    const command = parseCommand(message.text, self.username)
    const reply = (text: string) =>
      this.outbox.reply(
        job.message_id,
        toParts(text).map(part => ({ text: part })),
      )

    if (command.kind === 'set-prompt') {
      this.store.setPrompt(command.prompt, asker)
      return reply(`Group prompt set by ${asker}. "system?" shows it, "reset" clears it.`)
    }
    if (command.kind === 'reset-prompt') {
      this.store.setPrompt('', asker)
      return reply('Group prompt cleared. Back to my default.')
    }
    const prompt = this.store.prompt()
    if (command.kind === 'show-prompt') {
      return reply(
        prompt
          ? `Set by ${prompt.set_by} at ${this.at(prompt.set_at)}:\n${prompt.text}`
          : 'No group prompt yet. Set one with "system: ..."',
      )
    }

    if (command.kind === 'show-memory') return reply(this.memory.report(this.tree.progress()))
    if (command.kind === 'show-usage') {
      return reply(usageReport(this.store, this.at, Number(this.env.DAILY_USD)))
    }

    if (this.store.answersSince(message.sender, Date.now() - USER_WINDOW_MS) >= USER_ANSWERS) {
      return this.store.closeJob(job.message_id, 'dropped')
    }
    if (!this.affordable()) return reply("I've used up today's Gemini budget. Try me tomorrow.")
    if (job.attempts >= MAX_ATTEMPTS) {
      return reply(GAVE_UP)
    }
    // Counted before it starts, so a question that crashes the bot cannot hold up the others.
    this.store.retryJob(job.message_id, Date.now() + this.active() * 2 ** job.attempts)
    try {
      const parts = await this.think(instagram, message.ts, {
        self,
        members: new Set(thread.users.map(user => user.fbid)),
        asker: message.sender,
        text: command.text,
        quoted: message.reply_to ? this.store.message(message.reply_to) : undefined,
        rename: nickname => this.rename(message.sender, nickname),
      })
      this.outbox.reply(job.message_id, parts)
    } catch (error) {
      const known = error instanceof GeminiError
      const message = error instanceof Error ? error.message : String(error)
      console.warn(`answer attempt ${job.attempts + 1} failed: ${message}`)
      this.store.set('answerError', { message, at: Date.now() })
      if ((!known || error.retryable) && job.attempts + 1 < MAX_ATTEMPTS) return
      reply(known ? "Gemini isn't answering right now. Ask me again in a few minutes." : GAVE_UP)
    }
  }

  /** Answers from the chat as it was at `until`. What it did and cost is kept in `lastAnswer`. */
  private async think(instagram: InstagramClient, until: number, request: Request) {
    const began = Date.now()
    const day = this.day()
    const spent = { usd: 0, input: 0, cached: 0, output: 0 }
    const { parts, turns, lookups } = await answer(
      {
        env: this.env,
        store: this.store,
        memory: this.memory,
        tree: this.tree,
        log: this.chatLog(until, request.self),
        instagram,
        at: this.at,
        affordable: () => this.affordable(),
        charge: usage => {
          this.store.addSpend(day, usage)
          for (const key of ['usd', 'input', 'cached', 'output'] as const) spent[key] += usage[key]
        },
      },
      request,
    )
    this.store.countAnswer(day, request.rename ? request.asker : 'dry run', spent.usd)
    this.store.set('lastAnswer', { at: began, ms: Date.now() - began, turns, ...spent, lookups })
    return parts
  }

  /** Asks as someone in the chat without posting anything or changing any name. */
  async dryRun(username: string, request: string) {
    const self = this.store.get<Self>('self')
    const people = this.store.people()
    const asker = people.find(person => person.username === username)
    if (!self || !asker) return { error: `no saved person has the username "${username}"` }
    if (!this.affordable()) return { error: "today's Gemini budget is used up" }
    try {
      const parts = await this.think(this.client(), Date.now(), {
        self,
        members: new Set(people.filter(p => !p.fbid.startsWith('export:')).map(p => p.fbid)),
        asker: asker.fbid,
        text: request,
        quoted: undefined,
        rename: null,
      })
      const pictures = []
      for (const { text, image } of parts) {
        if (!image) continue
        // An upload is not visible to anyone, and shows whether Instagram takes the picture.
        const uploaded = await this.client()
          .upload(image, String(Date.now()))
          .then(() => true)
          .catch(String)
        pictures.push({ text, uploaded, png: new Uint8Array(image).toBase64() })
      }
      const texts = parts.filter(part => !part.image).map(part => part.text)
      return { parts: texts, pictures, ...this.store.get<object>('lastAnswer') }
    } catch (error) {
      if (error instanceof GeminiError) return { error: `Gemini: ${error.message}` }
      throw error
    }
  }

  memories() {
    return this.memory.all()
  }

  forgetMemory(name: string) {
    return { result: this.memory.forget(name) }
  }

  /** Rewrites the note on how the group talks now, instead of once a day. */
  async learnVoice() {
    const self = this.store.get<Self>('self')
    if (!self) return { error: 'it has not read the chat yet' }
    return this.background.learnVoice(self.username, this.chatLog(Date.now(), self))
  }

  importHistory(messages: ImportedMessage[]) {
    return this.store.importHistory(messages)
  }

  private chatLog(until: number, self: Self) {
    return new ChatLog(this.store.conversation(until, self), this.store.people(), this.at)
  }

  private affordable() {
    return (this.store.spend(this.day())?.usd ?? 0) < Number(this.env.DAILY_USD)
  }

  /** Applies a nickname request and says what happened, for the model to pass on. */
  private rename(fbid: string, requested: string) {
    const before = this.store.names().get(fbid)
    const nickname = cleanName(requested)
    if (requested.trim() && !nickname) return 'Not saved. It has no letters or digits in it.'
    if (!this.store.saveNickname(fbid, nickname)) {
      return `Not saved. Someone else here already goes by "${nickname}".`
    }
    return nickname
      ? `Saved. ${before} is now called "${nickname}".`
      : `Removed. ${before} is now called "${this.store.names().get(fbid)}".`
  }

  private nextDelay(thread: Thread, backfilling: boolean) {
    const newest = Math.max(0, ...thread.page.messages.map(message => message.ts))
    const busy = backfilling || this.store.waitingJobs().length > 0
    return busy || Date.now() - newest < ACTIVE_WINDOW_MS
      ? this.active()
      : Number(this.env.POLL_IDLE_MS)
  }

  private active() {
    return Number(this.env.POLL_ACTIVE_MS)
  }

  private day() {
    return this.at(Date.now()).slice(0, 10)
  }

  private state() {
    return this.store.get<State>('state') ?? { mode: 'running' as const, at: 0 }
  }

  private setState(mode: State['mode'], reason?: string) {
    this.store.set('state', { mode, reason, at: Date.now() } satisfies State)
  }
}
