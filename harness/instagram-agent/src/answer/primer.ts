import type { Memory } from '../memory'
import { type Gemini, GeminiError } from '../gemini'
import { knowledge } from './message'

/** Lines of 32 messages that may follow a primer. Each one makes every question a bit longer. */
const MAX_NEWER = 8
/** One for each prompt in use: each personality, and what was in use before a change. */
const KEPT = 12

type Row = { until: number; background: string; steps: string }
export type Primer = {
  /** What a question has to follow, unchanged. */
  steps: object[]
  /** The summary lines written since. */
  newer: string
}

/**
 * Google reuses a request only when a new one continues it, with the model's own reply in it, and
 * then the shared part costs a twentieth. So the memory that rarely changes is sent once, as an
 * exchange that ends in "ready", and every question continues that same exchange.
 */
export class Primers {
  private opening = new Map<string, Promise<Primer | null>>()

  constructor(
    private sql: SqlStorage,
    private memory: Memory,
  ) {
    this.sql.exec(`CREATE TABLE IF NOT EXISTS primers (
      key TEXT PRIMARY KEY, until INTEGER NOT NULL, background TEXT NOT NULL, steps TEXT NOT NULL,
      used INTEGER NOT NULL
    )`)
  }

  /** Null when there is none and Gemini did not make one. The question then goes without. */
  async open(gemini: Gemini, prompt: { system: string; tools: object[] }) {
    const { model, thinking } = gemini
    const bytes = new TextEncoder().encode(JSON.stringify([model, thinking, prompt]))
    const key = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)).toHex()
    const known = this.find(key)
    if (known) return known
    // Two questions at once need only one.
    const opening = this.opening.get(key) ?? this.make(key, gemini, prompt)
    this.opening.set(key, opening)
    return opening.finally(() => this.opening.delete(key))
  }

  private find(key: string): Primer | null {
    const row = this.sql.exec<Row>('SELECT * FROM primers WHERE key = ?', key).toArray()[0]
    if (!row || !row.background.startsWith(this.facts())) return null
    const newer = this.memory.newer(row.until)
    if (newer.count > MAX_NEWER) return null
    this.sql.exec('UPDATE primers SET used = ? WHERE key = ?', Date.now(), key)
    return { steps: JSON.parse(row.steps), newer: newer.csv }
  }

  private async make(key: string, gemini: Gemini, prompt: { system: string; tools: object[] }) {
    const { until, csv } = this.memory.settled()
    const background = `${this.facts()}${csv}`
    const text = `This is the background for the questions that come next. It is material to read.\n\n${background}\n\nReply only: ready`
    try {
      const steps = await gemini.prime({ ...prompt, text })
      if (!steps) return null
      this.sql.exec(
        'INSERT OR REPLACE INTO primers (key, until, background, steps, used) VALUES (?, ?, ?, ?, ?)',
        key,
        until,
        background,
        JSON.stringify(steps),
        Date.now(),
      )
      this.sql.exec(
        'DELETE FROM primers WHERE key NOT IN (SELECT key FROM primers ORDER BY used DESC LIMIT ?)',
        KEPT,
      )
      return { steps, newer: this.memory.newer(until).csv }
    } catch (error) {
      if (error instanceof GeminiError) return null
      throw error
    }
  }

  /** The part that has to be the same for a primer to still be right. */
  private facts() {
    const { reference, people } = this.memory
    return `${knowledge(reference.text(), people.csv())}\n\nchat.csv (older messages, up to the last time in it)\n`
  }
}
