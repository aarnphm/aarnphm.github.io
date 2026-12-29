import { DurableObject } from 'cloudflare:workers'
import type { AgentEnv } from './env'
import { ChatLog } from './chat-log'
import { findTags, isAddressed, parseCommand, type Self } from './commands'
import { converse, GeminiError } from './gemini'
import {
  type ChatMessage,
  HaltError,
  InstagramClient,
  parseCookies,
  RateLimitError,
  type Session,
  type Thread,
} from './instagram'
import { cleanName } from './names'
import { systemPrompt } from './prompt'
import { buildInput, clock, toParts } from './reply'
import { type ImportedMessage, type Job, type OutboxRow, Store } from './store'
import { toolbox } from './tools'

const MAX_ATTEMPTS = 5
const MAX_GAP_PAGES = 25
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

/** Instagram's client-chosen message id: milliseconds in the high bits, random in the low 22. */
function newSendId() {
  const low = crypto.getRandomValues(new Uint32Array(1))[0]! & 0x3fffff
  return ((BigInt(Date.now()) << 22n) | BigInt(low)).toString()
}

/** One group chat: polls it, keeps its log, and answers the messages that address the bot. */
export class ChatAgent extends DurableObject<AgentEnv> {
  private store: Store
  private at: (ts: number) => string

  constructor(ctx: DurableObjectState, env: AgentEnv) {
    super(ctx, env)
    this.store = new Store(ctx.storage)
    this.at = clock(env.TIME_ZONE)
  }

  /** Called by cron. New cookies clear a halt; a pause lasts until /resume. */
  async ensureRunning() {
    if (!this.env.INSTAGRAM_COOKIES || !this.env.INSTAGRAM_THREAD_ID) return
    const seed = await fingerprint(this.env.INSTAGRAM_COOKIES)
    if (this.store.get<string>('seed') !== seed) {
      const cookies = parseCookies(this.env.INSTAGRAM_COOKIES)
      this.store.set('session', { cookies, claim: '', tokens: null } satisfies Session)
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

  /** Constant polling keeps an old object alive across deploys, so the Worker asks it to leave. */
  restartIfOutdated(version: string) {
    if (version !== this.env.VERSION.id) this.ctx.abort('replaced by a newer version')
  }

  async status() {
    const day = this.day()
    return {
      ...this.state(),
      version: this.env.VERSION.id.slice(0, 8),
      secrets: {
        gemini: !!this.env.GEMINI_API_KEY,
        cookies: !!this.env.INSTAGRAM_COOKIES,
        thread: !!this.env.INSTAGRAM_THREAD_ID,
      },
      account: this.store.get<Self>('self')?.username ?? null,
      lastPoll: this.store.get<number>('lastPoll'),
      lastError: this.store.get('lastError'),
      lastGeminiError: this.store.get('geminiError'),
      messages: this.store.count(),
      backfill: this.store.get<Backfill>('backfill')?.done ? 'done' : 'running',
      waiting: this.store.waitingJobs().length + this.store.unsent().length,
      prompt: this.store.prompt(),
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
    this.store.set('failures', 0)
    this.store.delete('lastError')
    await this.ctx.storage.deleteAlarm()
    this.setState('running')
    await this.ensureRunning()
    return this.status()
  }

  private async tick() {
    const session = this.store.get<Session>('session')
    if (!session) throw new Error('no Instagram session')
    const instagram = new InstagramClient(
      session,
      this.env.INSTAGRAM_ORIGIN ?? 'https://www.instagram.com',
      next => this.store.set('session', next),
    )
    const thread = await instagram.thread(this.env.INSTAGRAM_THREAD_ID ?? '')
    const self: Self = { fbid: thread.viewer.fbid, username: thread.viewer.username }
    this.store.set('self', self)
    this.store.putUsers([thread.viewer, ...thread.users])
    await this.ingest(instagram, thread, self)
    this.store.set('lastPoll', Date.now())

    await this.flush(instagram, thread)
    for (const job of this.store.waitingJobs()) {
      if (job.next_at > Date.now()) continue
      await this.answer(job, thread, self)
      await this.flush(instagram, thread)
    }
    const backfilling = await this.backfill(instagram, thread.id)
    return this.nextDelay(thread, backfilling)
  }

  /** Reads back to the last known message, so a burst longer than one page leaves no hole. */
  private async ingest(instagram: InstagramClient, thread: Thread, self: Self) {
    const messages = [...thread.page.messages]
    let { older } = thread.page
    if (this.store.count() === 0) {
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
    const done = page.older === null || this.store.count() >= Number(this.env.BACKFILL_LIMIT)
    this.store.set('backfill', { cursor: page.older, done } satisfies Backfill)
    return !done
  }

  private async answer(job: Job, thread: Thread, self: Self) {
    const message = this.store.message(job.message_id)
    if (!message) return this.store.closeJob(job.message_id, 'dropped')
    const names = this.store.names()
    const asker = names.get(message.sender) ?? 'someone'
    const command = parseCommand(message.text, self.username)
    const reply = (text: string) => this.store.answerJob(job.message_id, toParts(text), newSendId)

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

    if (this.store.answersSince(message.sender, Date.now() - USER_WINDOW_MS) >= USER_ANSWERS) {
      return this.store.closeJob(job.message_id, 'dropped')
    }
    if (!this.affordable()) return reply("I've used up today's Gemini budget. Try me tomorrow.")
    try {
      const text = await this.think({
        self,
        members: new Set(thread.users.map(user => user.fbid)),
        asker: message.sender,
        until: message.ts,
        request: command.text,
        quoted: message.reply_to ? this.store.message(message.reply_to) : undefined,
        rename: nickname => this.rename(message.sender, nickname),
      })
      reply(text || "Gemini didn't return any text for that one.")
    } catch (error) {
      if (!(error instanceof GeminiError)) throw error
      console.warn(`gemini attempt ${job.attempts + 1} failed: ${error.message}`)
      this.store.set('geminiError', { message: error.message, at: Date.now() })
      if (error.retryable && job.attempts + 1 < MAX_ATTEMPTS) {
        return this.store.retryJob(job.message_id, Date.now() + this.active() * 2 ** job.attempts)
      }
      reply("Gemini isn't answering right now. Ask me again in a few minutes.")
    }
  }

  /** Answers one request from the stored chat. Everything it did is kept in `lastAnswer`. */
  private async think(options: {
    self: Self
    members: Set<string>
    asker: string
    until: number
    request: string
    quoted: { sender: string; text: string } | undefined
    rename: ((nickname: string) => string) | null
  }) {
    const { self, members, asker, until, request, quoted, rename } = options
    const began = Date.now()
    const day = this.day()
    const log = new ChatLog(this.store.conversation(until, self), this.store.people(), this.at)
    const spent = { usd: 0, input: 0, cached: 0, output: 0 }
    const outcome = await converse(
      this.env,
      {
        system: systemPrompt(self.username, this.store.prompt()),
        input: buildInput({ log, members, self, asker, request, quoted, at: this.at }),
        tools: toolbox(log, rename),
      },
      usage => {
        this.store.addSpend(day, usage)
        for (const key of ['usd', 'input', 'cached', 'output'] as const) spent[key] += usage[key]
        return this.affordable()
      },
    )
    this.store.countAnswer(day)
    const { turns, lookups } = outcome
    this.store.set('lastAnswer', { at: began, ms: Date.now() - began, turns, ...spent, lookups })
    return outcome.text
  }

  /** Asks as someone in the chat without posting anything or changing any name. */
  async dryRun(username: string, request: string) {
    const self = this.store.get<Self>('self')
    const people = this.store.people()
    const asker = people.find(person => person.username === username)
    if (!self || !asker) return { error: `no saved person has the username "${username}"` }
    if (!this.affordable()) return { error: "today's Gemini budget is used up" }
    try {
      const text = await this.think({
        self,
        members: new Set(people.filter(p => !p.fbid.startsWith('export:')).map(p => p.fbid)),
        asker: asker.fbid,
        until: Date.now(),
        request,
        quoted: undefined,
        rename: null,
      })
      return { parts: toParts(text), ...this.store.get<object>('lastAnswer') }
    } catch (error) {
      if (error instanceof GeminiError) return { error: `Gemini: ${error.message}` }
      throw error
    }
  }

  importHistory(messages: ImportedMessage[]) {
    return this.store.importHistory(messages)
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

  private async flush(instagram: InstagramClient, thread: Thread) {
    for (const row of this.store.unsent()) {
      if (row.tried_at && this.store.arrived(thread.viewer.fbid, row.text, row.tried_at)) {
        this.store.markSent(row)
        continue
      }
      if (row.tries >= MAX_ATTEMPTS) {
        console.error(`dropping the reply to ${row.message_id} after ${row.tries} failed sends`)
        this.store.dropReply(row.message_id)
        return
      }
      await this.send(instagram, thread, row)
    }
  }

  private async send(instagram: InstagramClient, thread: Thread, row: OutboxRow) {
    this.store.markTried(row)
    await instagram.send(thread.id, {
      text: row.text,
      replyTo: row.idx === 0 ? row.message_id : null,
      sendId: row.send_id,
      tags: findTags(row.text, thread.users),
    })
    this.store.markSent(row)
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
