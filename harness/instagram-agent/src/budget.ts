import type { Usage } from './gemini'
import type { Clock } from './text'

type Totals = { usd: number; answers: number }

const dollars = (usd: number) => `$${usd.toFixed(2)}`
const answers = (n: number) => `${n} ${n === 1 ? 'answer' : 'answers'}`

/** What Gemini has cost, and whether more may be spent today. */
export class Budget {
  constructor(
    private sql: SqlStorage,
    private at: Clock,
    private limit: number,
  ) {
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS spend (
        day TEXT PRIMARY KEY, usd REAL NOT NULL, answers INTEGER NOT NULL,
        input INTEGER NOT NULL, cached INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS answers (at INTEGER NOT NULL, sender TEXT NOT NULL, usd REAL NOT NULL);`)
  }

  charge({ usd, input, cached }: Usage) {
    this.sql.exec(
      `INSERT INTO spend (day, usd, answers, input, cached) VALUES (?, ?, 0, ?, ?)
       ON CONFLICT (day) DO UPDATE SET usd = usd + excluded.usd,
         input = input + excluded.input, cached = cached + excluded.cached`,
      this.day(),
      usd,
      input,
      cached,
    )
  }

  /** Whether today's spend is still under the limit, or under a share of it. */
  left(share = 1) {
    return this.today().usd < this.limit * share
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
