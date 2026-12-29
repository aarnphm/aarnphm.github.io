import type { ChatLog } from './chat-log'
import type { AgentEnv } from './env'
import type { Usage } from './gemini'
import type { Store } from './store'
import { type Memory, writeVoice } from './memory'
import { LEAF, type Tree } from './tree'

const HOUR_MS = 60 * 60_000
const DAY_MS = 24 * HOUR_MS
const QUIET_MS = 10 * 60_000
/** Enough new chat to change how the group sounds. */
const MIN_NEW_MESSAGES = 80
/** A question that arrives meanwhile waits at most this long, plus one request. */
const MAX_BUILD_MS = 8_000
const FAILED_MS = 10 * 60_000

type Voice = { next: number; until: number }

/** Learning from the chat between questions: the summary tree, and once a day how the group talks. */
export class Background {
  constructor(
    private env: AgentEnv,
    private store: Store,
    private memory: Memory,
    private tree: Tree,
    private today: () => string,
  ) {}

  async run(self: string, newest: number, log: () => ChatLog) {
    if (!this.affordable() || Date.now() < (this.store.get<number>('learnAfter') ?? 0)) return
    try {
      await this.grow(self, log)
      const { next, until } = this.voiceState()
      const quiet = Date.now() - newest > QUIET_MS || Date.now() - next > DAY_MS
      if (Date.now() < next || !quiet || this.store.countSince(until) < MIN_NEW_MESSAGES) return
      // Set first, so a failure waits an hour instead of repeating on every poll.
      this.store.set('voice', { next: Date.now() + HOUR_MS, until } satisfies Voice)
      await this.learnVoice(self, log())
    } catch (error) {
      console.warn('learning failed:', String(error))
      this.store.set('learnAfter', Date.now() + FAILED_MS)
    }
  }

  async learnVoice(self: string, log: ChatLog) {
    const now = Date.now()
    const text = await writeVoice(this.env, { self, memory: this.memory, log }, this.charge)
    this.store.set('voice', { next: now + DAY_MS, until: now } satisfies Voice)
    return { voice: text }
  }

  private async grow(self: string, log: () => ChatLog) {
    const complete = this.store.get<{ done: boolean }>('backfill')?.done ?? false
    // Reading the whole chat again is only worth it when there may be enough for another line.
    const size = `${Math.floor(this.store.count() / LEAF)} ${complete}`
    const grown = this.store.get('treeSize') !== size
    if (!grown && !this.tree.unfinished()) return
    const chat = log()
    if (grown) this.tree.grow(chat.rows, complete)
    this.store.set('treeSize', size)
    const began = Date.now()
    while (this.affordable() && Date.now() - began < MAX_BUILD_MS) {
      if (!(await this.tree.build(this.env, self, chat, this.charge))) return
    }
  }

  private charge = (usage: Usage) => this.store.addSpend(this.today(), usage)

  /** Half of the day's budget is kept for questions. */
  private affordable() {
    return (this.store.spend(this.today())?.usd ?? 0) < Number(this.env.DAILY_USD) / 2
  }

  private voiceState() {
    return this.store.get<Voice>('voice') ?? { next: 0, until: 0 }
  }
}
