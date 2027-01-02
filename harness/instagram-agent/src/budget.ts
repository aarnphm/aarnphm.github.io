import type { Usage } from './gemini'
import type { Clock } from './text'

export type HelperPurpose =
  | 'leaf'
  | 'merge'
  | 'voice'
  | 'profile'
  | 'reference'
  | 'reaction'
  | 'ack'
  | 'media'
  | 'url'
  | 'export'
  | 'primer'
export type AnswerPurpose = 'answer' | 'scheduled' | 'dry-run'
/**
 * How an answer gets its memory. `primed` is what people get: the short summary, sent ahead once.
 * The others put everything in the question, to compare: `compact` with the same summary, `full`
 * with a longer one, and `control` with the longer one in the old order.
 */
export const VARIANTS = ['primed', 'compact', 'full', 'control'] as const
export type Variant = (typeof VARIANTS)[number]
export type MeterKey = {
  purpose: HelperPurpose | AnswerPurpose
  model: string
  thinking: string
  phase: 'first' | 'followup' | 'single'
  variant: Variant | 'single'
}
type MeterRow = MeterKey & {
  day: string
  attempts: number
  successes: number
  unknown: number
  input: number
  output: number
  cached: number
  thought: number
  tool: number
  searches: number
  usd: number
}
const background = new Set<HelperPurpose | AnswerPurpose>([
  'leaf',
  'merge',
  'voice',
  'profile',
  'reference',
  'export',
])
const dimensions = 'day, purpose, model, thinking, phase, variant'

type Totals = { usd: number; answers: number }

const dollars = (usd: number) => `$${usd.toFixed(2)}`
const answers = (n: number) => `${n} ${n === 1 ? 'answer' : 'answers'}`

/** What Gemini has cost, and whether more may be spent today. */
export class Budget {
  // One object owns every request for this chat. No awaits between admission and reservation.
  private held = new Set<{ usd: number }>()

  constructor(
    private sql: SqlStorage,
    private at: Clock,
    private limit: number,
  ) {
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS model_usage (
        day TEXT NOT NULL, purpose TEXT NOT NULL, model TEXT NOT NULL, thinking TEXT NOT NULL,
        phase TEXT NOT NULL, variant TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
        successes INTEGER NOT NULL DEFAULT 0, unknown INTEGER NOT NULL DEFAULT 0,
        input INTEGER NOT NULL DEFAULT 0, cached INTEGER NOT NULL DEFAULT 0, output INTEGER NOT NULL DEFAULT 0,
        thought INTEGER NOT NULL DEFAULT 0, tool INTEGER NOT NULL DEFAULT 0, searches INTEGER NOT NULL DEFAULT 0,
        usd REAL NOT NULL DEFAULT 0, PRIMARY KEY (${dimensions})
      );
      CREATE TABLE IF NOT EXISTS spend (
        day TEXT PRIMARY KEY, usd REAL NOT NULL, answers INTEGER NOT NULL,
        input INTEGER NOT NULL, cached INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS answers (at INTEGER NOT NULL, sender TEXT NOT NULL, usd REAL NOT NULL);`)
  }

  reserve(purpose: MeterKey['purpose'], usd: number) {
    if (!this.fits(usd, background.has(purpose) ? 0.5 : 1)) return null
    const hold = { usd }
    this.held.add(hold)
    return () => this.held.delete(hold)
  }

  fits(usd: number, share = 1) {
    return this.remaining(share) >= usd
  }

  private remaining(share: number) {
    const held = [...this.held].reduce((n, item) => n + item.usd, 0)
    return this.limit * share - this.today().usd - held
  }

  meter(day = this.day()) {
    return this.sql
      .exec<MeterRow>(
        'SELECT * FROM model_usage WHERE day = ? ORDER BY purpose, model, thinking, phase, variant',
        day,
      )
      .toArray()
  }

  begin(key: MeterKey) {
    const day = this.day()
    const dims = [day, key.purpose, key.model, key.thinking, key.phase, key.variant]
    // Count it before the HTTP call. A lost response (even an eviction) leaves usage unknown.
    this.sql.exec(
      `INSERT INTO model_usage (${dimensions}, attempts, unknown) VALUES (?,?,?,?,?,?,1,1)
      ON CONFLICT (${dimensions}) DO UPDATE SET attempts=attempts+1, unknown=unknown+1`,
      ...dims,
    )
    return (usage: Usage & { thought: number; tool: number; searches: number }, known: boolean) => {
      this.sql.exec(
        `UPDATE model_usage SET successes=successes+1, unknown=unknown-?, input=input+?,
        cached=cached+?, output=output+?, thought=thought+?, tool=tool+?, searches=searches+?, usd=usd+?
        WHERE (day,purpose,model,thinking,phase,variant)=(?,?,?,?,?,?)`,
        Number(known),
        usage.input - usage.tool,
        usage.cached,
        usage.output - usage.thought,
        usage.thought,
        usage.tool,
        usage.searches,
        usage.usd,
        ...dims,
      )
      this.charge(day, usage)
    }
  }

  private charge(day: string, { usd, input, cached }: Usage) {
    this.sql.exec(
      `INSERT INTO spend (day, usd, answers, input, cached) VALUES (?, ?, 0, ?, ?)
       ON CONFLICT (day) DO UPDATE SET usd = usd + excluded.usd,
         input = input + excluded.input, cached = cached + excluded.cached`,
      day,
      usd,
      input,
      cached,
    )
  }

  /** Whether today's spend is still under the limit, or under a share of it. */
  left(share = 1) {
    return this.remaining(share) > 0
  }

  countAnswer(sender: string, usd: number) {
    this.sql.exec('UPDATE spend SET answers = answers + 1 WHERE day = ?', this.day())
    this.sql.exec('INSERT INTO answers (at, sender, usd) VALUES (?, ?, ?)', Date.now(), sender, usd)
  }

  today() {
    const day = this.day()
    const spent = this.sql
      .exec<Totals & { input: number; cached: number }>(
        'SELECT usd, answers, input, cached FROM spend WHERE day = ?',
        day,
      )
      .toArray()[0]
    return { day, limitUsd: this.limit, ...(spent ?? { usd: 0, answers: 0, input: 0, cached: 0 }) }
  }

  /** The reply to "usage?". It costs nothing, so it still works once the budget is gone. */
  report(names: Map<string, string>) {
    const today = this.today()
    const month = today.day.slice(0, 7)
    const total = this.sql
      .exec<Totals>(
        `SELECT COALESCE(SUM(usd), 0) AS usd, COALESCE(SUM(answers), 0) AS answers
         FROM spend WHERE day >= ?`,
        `${month}-01`,
      )
      .one()
    const people = new Map<string, number>()
    const asked = this.sql.exec<{ at: number; sender: string }>('SELECT at, sender FROM answers')
    for (const { at, sender } of asked) {
      const name = names.get(sender)
      if (name && this.at(at).startsWith(month)) people.set(name, (people.get(name) ?? 0) + 1)
    }
    const top = [...people].sort((a, b) => b[1] - a[1]).slice(0, 5)
    const each = total.answers ? `, about ${dollars(total.usd / total.answers)} each` : ''
    const share = Math.round((today.usd / this.limit) * 100)
    return [
      `Today: ${answers(today.answers)}, ${dollars(today.usd)} of ${dollars(this.limit)} (${share}%). It resets at midnight.`,
      `This month: ${answers(total.answers)}, ${dollars(total.usd)}${each}.`,
      ...(top.length ? [`Asked most: ${top.map(([name, n]) => `${name} ${n}`).join(', ')}.`] : []),
    ].join('\n')
  }

  private day() {
    return this.at(Date.now()).slice(0, 10)
  }
}
