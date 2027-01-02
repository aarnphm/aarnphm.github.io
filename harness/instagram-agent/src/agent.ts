import { DurableObject } from 'cloudflare:workers'
import type { AgentEnv } from './env'
import type { ChatMessage, Thread } from './instagram/data'
import { Answers } from './answer'
import { describeFiles, type MediaFile } from './answer/opener'
import { Primers } from './answer/primer'
import { Budget, type Variant } from './budget'
import { DEFAULT_NAME, isAddressed, type Self } from './chat/commands'
import { type ImportedMessage, Store } from './chat/store'
import { Events, record, recordTo, warn } from './events'
import { BudgetError, Gemini } from './gemini'
import { HaltError, InstagramClient, parseCookies, RateLimitError } from './instagram/client'
import { Live } from './instagram/live'
import { Outbox } from './instagram/outbox'
import { Memory } from './memory'
import { clock } from './text'

const MAX_GAP_PAGES = 25
/** Instagram lets people edit a message for this long. */
const EDITABLE_MS = 15 * 60_000
const ACTIVE_WINDOW_MS = 10 * 60_000
/** An open connection keeps the object awake and billed, so it closes when nobody is around. */
const LIVE_WINDOW_MS = 60 * 60_000
const MAX_BACKOFF_MS = 15 * 60_000
const RATE_LIMIT_BACKOFF_MS = 10 * 60_000

async function fingerprint(value: string) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value))
  return btoa(String.fromCharCode(...new Uint8Array(digest)))
}

/** One group chat: reads it when it changes, and gives each part of the bot its turn. */
export class ChatAgent extends DurableObject<AgentEnv> {
  private events: Events
  private store: Store
  private budget: Budget
  private memory: Memory
  private outbox: Outbox
  private answers: Answers
  private live: Live
  private instagram: InstagramClient | null = null
  private ticking = false
  private learning = false
  /** The chat changed since the last read began. */
  private changed = false
  private nextRead = 0
  private awakeSince = Date.now()

  constructor(ctx: DurableObjectState, env: AgentEnv) {
    super(ctx, env)
    const { storage } = ctx
    const at = clock(env.TIME_ZONE)
    this.events = new Events(storage.sql)
    recordTo(this.events)
    record('started', { version: env.VERSION.id.slice(0, 8) })
    this.store = new Store(storage, at)
    this.budget = new Budget(storage.sql, at, Number(env.DAILY_USD))
    const gemini = new Gemini(env, this.budget)
    this.memory = new Memory(storage, this.store, this.budget, gemini, at)
    this.outbox = new Outbox(storage, this.store, 0.1 * this.active())
    this.live = new Live(
      () => this.client(),
      () => this.onChange(),
      20 * this.active(),
    )
    const { store, budget, memory, live } = this
    const primers = new Primers(storage.sql, memory)
    const deps = { env, store, budget, memory, primers, at }
    this.answers = new Answers(deps, this.outbox, live, storage)
  }

  /** Called by cron. New cookies clear a halt; a pause lasts until /resume. */
  async ensureRunning() {
    if (!this.env.INSTAGRAM_COOKIES || !this.env.INSTAGRAM_THREAD_ID) return
    const seed = await fingerprint(this.env.INSTAGRAM_COOKIES)
    if (this.store.get('seed') !== seed) {
      const cookies = parseCookies(this.env.INSTAGRAM_COOKIES)
      this.store.saveSession({ cookies, claim: '', tokens: null })
      this.instagram = null
      this.store.set('seed', seed)
      if (this.state().mode === 'halted') this.setState('running')
    }
    if (this.state().mode !== 'running') return
    // Mentions from before the bot existed stay unanswered.
    if (this.store.get('startedAt') === null) this.store.set('startedAt', Date.now())
    if ((await this.ctx.storage.getAlarm()) === null) await this.ctx.storage.setAlarm(Date.now())
  }

  override async alarm() {
    if (this.state().mode !== 'running') return this.live.listen(false)
    // Cloudflare sometimes drops a quiet object with its connection, without an error. Waking often
    // keeps it here, or opens the connection again.
    if (this.live.connected && !this.changed && Date.now() < this.nextRead)
      return this.wakeIn(Math.min(this.active(), this.nextRead - Date.now()))
    let delay: number
    this.ticking = true
    this.changed = false
    try {
      delay = await this.tick()
      this.store.set('failures', 0)
      this.store.delete('lastError')
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      warn('tick failed:', message)
      if (error instanceof HaltError) {
        this.live.listen(false)
        return this.setState('halted', message)
      }
      const failures = (this.store.get('failures') ?? 0) + 1
      this.store.set('failures', failures)
      this.store.set('lastError', { message, at: Date.now() })
      const base = error instanceof RateLimitError ? RATE_LIMIT_BACKOFF_MS : this.active()
      delay = Math.min(base * 2 ** (failures - 1), MAX_BACKOFF_MS)
    } finally {
      this.ticking = false
    }
    this.nextRead = Date.now() + delay
    if (this.state().mode !== 'running') return
    await this.wakeIn(this.live.connected ? Math.min(delay, this.active()) : delay)
  }

  private wakeIn(ms: number) {
    return this.ctx.storage.setAlarm(Date.now() + ms)
  }

  /** Reads the chat now, unless it is backing off from an error. */
  private onChange() {
    this.changed = true
    const calm = this.state().mode === 'running' && !this.store.get('failures')
    if (calm && !this.ticking) this.ctx.waitUntil(this.ctx.storage.setAlarm(Date.now()))
  }

  /** Cloudflare swaps the code within 30 seconds of a deploy. This does it now, for new cookies. */
  restartIfOutdated(version: string) {
    if (version !== this.env.VERSION.id) this.ctx.abort('replaced by a newer version')
  }

  async status() {
    return {
      ...this.state(),
      version: this.env.VERSION.id.slice(0, 8),
      awakeSince: this.awakeSince,
      secrets: {
        gemini: !!this.env.GEMINI_API_KEY,
        cookies: !!this.env.INSTAGRAM_COOKIES,
        thread: !!this.env.INSTAGRAM_THREAD_ID,
      },
      account: this.store.get('self')?.username ?? null,
      lastPoll: this.store.get('lastPoll'),
      lastError: this.store.get('lastError'),
      lastAnswerError: this.store.get('answerError'),
      messages: this.store.count(),
      backfill: this.store.get('backfill')?.done ? 'done' : 'running',
      live: this.live.connected ? 'connected' : (this.live.problem ?? 'closed'),
      waiting: this.store.waitingJobs().length + this.outbox.waiting().length,
      prompt: this.store.prompt(),
      tree: this.memory.progress(),
      lastAnswer: this.store.get('lastAnswer'),
      today: this.budget.today(),
      meter: this.budget.meter(),
      stored: this.store.sizes(),
      nextPoll: await this.ctx.storage.getAlarm(),
    }
  }

  meter(day?: string) {
    return this.budget.meter(day)
  }

  eventsAfter(id: number) {
    return this.events.after(id, this.store)
  }

  log(username: string | null) {
    return this.store.newest(username)
  }

  personas() {
    const { personas } = this.answers
    const active = this.store.names().get(this.store.get('self')?.fbid ?? '') ?? DEFAULT_NAME
    const bob = personas.find(DEFAULT_NAME) ?? {
      text: '(the prompt in src/answer/prompt.ts)',
      model: null,
      thinking: null,
    }
    const others = personas.all().filter(({ name }) => name !== DEFAULT_NAME)
    return [{ ...bob, name: DEFAULT_NAME }, ...others].map(({ name, text, model, thinking }) => ({
      name,
      text,
      model: model ?? this.env.GEMINI_MODEL,
      thinking: thinking ?? this.env.GEMINI_THINKING,
      active: name === active,
    }))
  }

  /** Each of these returns what is wrong, or every personality as it is now. */
  usePersona(name: string) {
    const self = this.store.get('self')
    if (!self) return { error: 'The bot has not read the chat yet.' }
    const error = this.answers.become(name, self)
    return error ? { error } : this.personas()
  }

  /** Takes over the Markdown files. Whoever answers by default stays so under a new name. */
  pushPersonas(files: Record<string, string>, all: boolean) {
    const self = this.store.get('self')
    if (!self) return { error: 'The bot has not read the chat yet.' }
    const active = this.personas().find(persona => persona.active)?.name ?? DEFAULT_NAME
    const others = this.store.people().filter(({ fbid }) => fbid !== self.fbid)
    const result = this.answers.personas.push(files, all, others)
    if ('error' in result) return { error: result.error }
    const { changes, renamed } = result
    if (active !== DEFAULT_NAME) {
      const now = renamed.get(active) ?? active
      this.answers.become(this.answers.personas.find(now) ? now : DEFAULT_NAME, self)
    }
    return { changes, personas: this.personas() }
  }

  removePersona(name: string) {
    const persona = this.personas().find(p => p.name.toLowerCase() === name.trim().toLowerCase())
    if (!persona) return { error: `There is no personality called ${name}.` }
    if (persona.active && persona.name !== DEFAULT_NAME) {
      return { error: `${persona.name} is in use. Switch to another one first.` }
    }
    this.answers.personas.remove(persona.name)
    return this.personas()
  }

  users() {
    return this.store.users()
  }

  async pause() {
    this.setState('paused')
    this.live.listen(false)
    await this.ctx.storage.deleteAlarm()
    return this.status()
  }

  async resume() {
    const session = this.store.session()
    if (session) this.store.saveSession({ ...session, tokens: null })
    this.instagram = null
    this.store.set('failures', 0)
    this.store.delete('lastError')
    await this.ctx.storage.deleteAlarm()
    this.live.reset()
    this.setState('running')
    await this.ensureRunning()
    return this.status()
  }

  /** Shared, so a dry run and a poll cannot overwrite each other's new cookies. */
  private client() {
    if (this.instagram) return this.instagram
    const session = this.store.session()
    if (!session) throw new Error('no Instagram session')
    const origin = this.env.INSTAGRAM_ORIGIN ?? 'https://www.instagram.com'
    this.instagram = new InstagramClient(session, origin, next => this.store.saveSession(next))
    return this.instagram
  }

  private async tick() {
    const instagram = this.client()
    const thread = await instagram.thread(this.env.INSTAGRAM_THREAD_ID ?? '')
    const { fbid, username } = thread.viewer
    this.store.putUsers([{ ...thread.viewer, fullName: DEFAULT_NAME }, ...thread.users])
    // The name of another personality is kept as its nickname.
    const name = this.store.names().get(fbid) ?? DEFAULT_NAME
    const names = [DEFAULT_NAME, ...this.answers.personas.all().map(persona => persona.name)]
    const self: Self = { fbid, username, name, names: [...new Set(names)] }
    this.store.set('self', self)
    await this.ingest(instagram, thread, self)
    this.store.set('lastPoll', Date.now())

    await this.answers.run(instagram, thread, self)
    const backfilling = await this.backfill(instagram, thread.id)
    const newest = Math.max(0, ...thread.page.messages.map(message => message.ts))
    this.live.listen(Date.now() - newest < LIVE_WINDOW_MS)
    this.learn(self, newest)
    if (this.changed) return 0
    const untilTask = (this.answers.tasks.next() ?? Infinity) - Date.now()
    return Math.max(0, Math.min(this.nextDelay(newest, backfilling), untilTask))
  }

  /** Updates the memory in the background, so that a question never waits for it. */
  private learn(self: Self, newest: number) {
    if (this.learning) return
    this.learning = true
    const learnt = this.memory.learn(self, newest, () => this.store.chatLog(Date.now(), self))
    this.ctx.waitUntil(learnt.finally(() => (this.learning = false)))
  }

  /** Reads back to the last known message, so a burst longer than one page leaves no hole. */
  private async ingest(instagram: InstagramClient, thread: Thread, self: Self) {
    const messages = [...thread.page.messages]
    let { older } = thread.page
    if (this.store.count() === 0) {
      this.store.set('backfill', { cursor: older, done: older === null })
    } else {
      // Every 5 minutes it reads on through everything that can still change. In a busy chat most
      // of that is no longer among the newest messages.
      const pause = 20 * this.active()
      const sweeping = Date.now() - (this.store.get('swept') ?? 0) > pause
      const until = sweeping ? Date.now() - EDITABLE_MS - 2 * pause : Infinity
      if (sweeping) this.store.set('swept', Date.now())
      for (let page = 0; older && page < MAX_GAP_PAGES; page++) {
        const reached = messages.some(message => message.ts < until)
        if (reached && messages.some(message => this.store.has(message.id))) break
        const next = await instagram.olderMessages(thread.id, older)
        messages.push(...next.messages)
        older = next.older
      }
    }
    const startedAt = this.store.get('startedAt') ?? Date.now()
    this.store.ingest(
      messages,
      (message: ChatMessage) => message.ts >= startedAt && this.addressed(message, self),
      true,
    )
  }

  private addressed(message: ChatMessage, self: Self) {
    return isAddressed(message, self, message.replyTo ? this.store.thread(message.replyTo) : [])
  }

  private async backfill(instagram: InstagramClient, threadId: string) {
    const state = this.store.get('backfill')
    if (!state || state.done || !state.cursor) return false
    const page = await instagram.olderMessages(threadId, state.cursor)
    this.store.ingest(page.messages, () => false, false)
    const done = page.older === null || this.store.countRead() >= Number(this.env.BACKFILL_LIMIT)
    this.store.set('backfill', { cursor: page.older, done })
    return !done
  }

  dryRun(username: string, request: string, variant: Variant) {
    return this.answers.dryRun(this.client(), username, request, variant)
  }

  memories(drawn: boolean) {
    const { memory } = this
    return {
      voice: memory.voice(),
      people: memory.people.all(),
      reference: memory.reference.text()?.split('\n') ?? [],
      notes: memory.notes(),
      tree: drawn ? memory.lines() : memory.summary().split('\n'),
    }
  }

  /** What the newest web answers were based on. */
  sources() {
    return this.answers.receipts.newest()
  }

  /** Rewrites the notes on how the group talks and on each person now, instead of once a day. */
  async learnVoice() {
    if (!this.budget.left(0.5)) return { error: 'half of the daily budget is used' }
    const self = this.store.get('self')
    if (!self) return { error: 'it has not read the chat yet' }
    const log = this.store.chatLog(Date.now(), self)
    const work = await Promise.allSettled([
      this.memory.learnVoice(self, log),
      this.memory.people.learn(self, log, { quiet: true, all: true }),
      this.memory.learnReference(self),
    ])
    for (const result of work) {
      if (result.status !== 'rejected') continue
      if (result.reason instanceof BudgetError) return { error: result.reason.message }
      throw result.reason
    }
    return this.memories(false)
  }

  /** Describes the files of one saved message from an export, unless that was done before. */
  async describe(ts: number, files: MediaFile[]) {
    const message = this.store.mediaAt(ts)
    if (!message) return 'no saved message matches'
    if (message.seen) return 'already described'
    // The rest of the day's budget is for answers.
    if (!this.budget.left(0.5)) return 'half of the daily budget is used, so run it again tomorrow'
    try {
      const note = await describeFiles(new Gemini(this.env, this.budget), files)
      if (!note) return 'Gemini wrote nothing'
      this.store.saveSeen(message.id, note)
      return 'described'
    } catch (error) {
      return `Gemini failed: ${error instanceof Error ? error.message : String(error)}`
    }
  }

  importHistory(messages: ImportedMessage[]) {
    return this.store.importHistory(messages)
  }

  private nextDelay(newest: number, backfilling: boolean) {
    const busy = backfilling || this.store.waitingJobs().length > 0
    if (this.live.connected && !busy) return 4 * this.active()
    return busy || Date.now() - newest < ACTIVE_WINDOW_MS
      ? this.active()
      : Number(this.env.POLL_IDLE_MS)
  }

  private active() {
    return Number(this.env.POLL_ACTIVE_MS)
  }

  private state() {
    return this.store.get('state') ?? { mode: 'running' as const, at: 0 }
  }

  private setState(mode: 'running' | 'paused' | 'halted', reason?: string) {
    this.store.set('state', { mode, reason, at: Date.now() })
    record('state', { mode, reason })
  }
}
