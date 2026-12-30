import { DurableObject } from 'cloudflare:workers'
import type { AgentEnv } from './env'
import type { ChatMessage, Thread } from './instagram/data'
import { Answers } from './answer'
import { Budget } from './budget'
import { isAddressed, type Self } from './chat/commands'
import { type ImportedMessage, Store } from './chat/store'
import { Gemini } from './gemini'
import { HaltError, InstagramClient, parseCookies, RateLimitError } from './instagram/client'
import { Outbox } from './instagram/outbox'
import { Memory } from './memory'
import { clock } from './text'

const MAX_GAP_PAGES = 25
/** Instagram lets people edit a message for this long. */
const EDITABLE_MS = 15 * 60_000
const ACTIVE_WINDOW_MS = 10 * 60_000
const MAX_BACKOFF_MS = 15 * 60_000
const RATE_LIMIT_BACKOFF_MS = 10 * 60_000

async function fingerprint(value: string) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value))
  return btoa(String.fromCharCode(...new Uint8Array(digest)))
}

/** One group chat: polls it, and gives each part of the bot its turn. */
export class ChatAgent extends DurableObject<AgentEnv> {
  private store: Store
  private budget: Budget
  private memory: Memory
  private outbox: Outbox
  private answers: Answers
  private instagram: InstagramClient | null = null
  private awakeSince = Date.now()

  constructor(ctx: DurableObjectState, env: AgentEnv) {
    super(ctx, env)
    const { storage } = ctx
    const at = clock(env.TIME_ZONE)
    this.store = new Store(storage, at)
    this.budget = new Budget(storage.sql, at, Number(env.DAILY_USD))
    const gemini = new Gemini(env, this.budget)
    this.memory = new Memory(storage, this.store, this.budget, gemini, at)
    this.outbox = new Outbox(storage, this.store)
    const { store, budget, memory } = this
    this.answers = new Answers({ env, store, budget, memory, at }, this.outbox, storage.sql)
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
      const failures = (this.store.get('failures') ?? 0) + 1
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
      waiting: this.store.waitingJobs().length + this.outbox.waiting().length,
      prompt: this.store.prompt(),
      tree: this.memory.progress(),
      lastAnswer: this.store.get('lastAnswer'),
      today: this.budget.today(),
      stored: this.store.sizes(),
      nextPoll: await this.ctx.storage.getAlarm(),
    }
  }

  log(username: string | null) {
    return this.store.newest(username)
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
    const session = this.store.session()
    if (session) this.store.saveSession({ ...session, tokens: null })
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
    const session = this.store.session()
    if (!session) throw new Error('no Instagram session')
    const origin = this.env.INSTAGRAM_ORIGIN ?? 'https://www.instagram.com'
    this.instagram = new InstagramClient(session, origin, next => this.store.saveSession(next))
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

    await this.answers.run(instagram, thread, self)
    const backfilling = await this.backfill(instagram, thread.id)
    const newest = Math.max(0, ...thread.page.messages.map(message => message.ts))
    await this.memory.learn(self, newest, {
      log: () => this.store.chatLog(Date.now(), self),
      stop: () => false,
    })
    return this.nextDelay(thread, backfilling)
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
    const quoted = message.replyTo ? this.store.message(message.replyTo) : undefined
    return isAddressed(
      { ...message, replyToSender: message.replyToSender ?? quoted?.sender ?? null },
      self,
    )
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

  dryRun(username: string, request: string) {
    return this.answers.dryRun(this.client(), username, request)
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
    const self = this.store.get('self')
    if (!self) return { error: 'it has not read the chat yet' }
    const log = this.store.chatLog(Date.now(), self)
    const [voice] = await Promise.all([
      this.memory.learnVoice(self, log),
      this.memory.people.learn(self, log, { quiet: true, all: true }),
      this.memory.learnReference(self),
    ])
    return { ...this.memories(false), voice }
  }

  importHistory(messages: ImportedMessage[]) {
    return this.store.importHistory(messages)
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

  private state() {
    return this.store.get('state') ?? { mode: 'running' as const, at: 0 }
  }

  private setState(mode: 'running' | 'paused' | 'halted', reason?: string) {
    this.store.set('state', { mode, reason, at: Date.now() })
  }
}
