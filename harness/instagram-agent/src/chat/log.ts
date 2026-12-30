import { linksIn } from '../answer/links'
import { type Clock, toCsv } from '../text'
import { ToolError } from '../tool'
import { displayName, namesOf, type Person } from './people'

export type LogRow = {
  id: number
  ts: number
  sender: string
  text: string
  reply_to: number | null
  /** The bot wrote it, or it was written to the bot. */
  withBot: boolean
}
type Range = { person?: string; after?: string; before?: string }

const MAX_TEXT = 600
const DAYS = 30
const fold = (text: string) => text.normalize('NFKC').toLowerCase()

/** The whole chat, oldest first, and the lookups the model can run on it. */
export class ChatLog {
  private people: Map<string, Person>
  private position: Map<number, number>
  private folded: string[] | null = null

  constructor(
    readonly rows: LogRow[],
    people: Person[],
    private at: Clock,
  ) {
    this.people = new Map(people.map(person => [person.fbid, person]))
    this.position = new Map(rows.map((row, index) => [row.id, index]))
  }

  name(fbid: string) {
    const person = this.people.get(fbid)
    return person ? displayName(person) : 'someone'
  }

  facts(asker: string) {
    // A question to the bot does not show that they had read the chat, so a catch-up starts earlier.
    const last = this.rows.findLast(row => row.sender === asker && !row.withBot)
    return [
      ['messages_in_log', this.rows.length],
      ['log_starts', this.rows[0] ? this.at(this.rows[0].ts) : 'empty'],
      ['log_ends', this.rows.length ? this.at(this.rows.at(-1)!.ts) : 'empty'],
      ['asker_last_wrote', last ? this.at(last.ts) : 'never'],
      ['asker_last_message_id', last?.id],
      [
        'messages_after_asker_last_wrote',
        last ? this.rows.length - 1 - this.position.get(last.id)! : '',
      ],
    ] satisfies [string, string | number | undefined][]
  }

  /** Everyone in the chat or in the log. */
  peopleCsv(members: Set<string>) {
    const seen = new Map<string, { n: number; last: number }>()
    for (const row of this.rows)
      seen.set(row.sender, { n: (seen.get(row.sender)?.n ?? 0) + 1, last: row.ts })
    const rows = [...this.people.values()]
      .filter(person => members.has(person.fbid) || seen.has(person.fbid))
      .map(person => ({
        person,
        n: seen.get(person.fbid)?.n ?? 0,
        last: seen.get(person.fbid)?.last,
      }))
      .sort((a, b) => b.n - a.n)
    return toCsv(
      ['name', 'username', 'in_chat', 'messages', 'last_wrote'],
      rows.map(({ person, n, last }) => [
        displayName(person),
        person.username,
        members.has(person.fbid) ? 'yes' : 'no',
        n,
        last ? this.at(last) : '',
      ]),
    )
  }

  links() {
    return this.rows.flatMap(row => linksIn(row.text))
  }

  daysCsv() {
    return toCsv(['day', 'messages'], this.tally(this.rows, 'day').slice(-DAYS))
  }

  /** Messages from one moment to another, both included. */
  span(from: number, to: number) {
    return this.csv(this.rows.filter(row => row.ts >= from && row.ts <= to))
  }

  recentCsv(limit: number) {
    return this.csv(this.rows.slice(-limit))
  }

  /** Messages with any of the terms. Matching ignores case and styled letters. */
  search(query: Range & { terms: string[]; context?: number; limit: number }) {
    const terms = query.terms.map(fold).filter(term => term.trim())
    if (!terms.length) throw new ToolError('terms is empty')
    const [from, to] = this.window(query)
    const people = this.senders(query.person)
    const text = (this.folded ??= this.rows.map(row => fold(row.text)))
    const hits: number[] = []
    const perTerm = terms.map(() => 0)
    for (let i = from; i < to; i++) {
      if (people && !people.has(this.rows[i]!.sender)) continue
      const found = terms.map(term => text[i]!.includes(term))
      found.forEach((yes, t) => yes && perTerm[t]!++)
      if (found.some(Boolean)) hits.push(i)
    }
    const shown = hits.slice(-query.limit)
    const counts = query.terms.map((term, t) => `${term}: ${perTerm[t]}`).join('; ')
    const more =
      hits.length > shown.length
        ? ` Showing the newest ${shown.length}. For older ones, set before to ${this.at(this.rows[shown[0]!]!.ts)}.`
        : ''
    const note = `${hits.length} messages match (${counts}).${more}`
    if (!hits.length) return note
    const around = query.context ?? 0
    const wanted = new Set<number>()
    for (const hit of shown) {
      for (let i = hit - around; i <= hit + around; i++) if (this.rows[i]) wanted.add(i)
    }
    const rows = [...wanted].sort((a, b) => a - b).map(i => this.rows[i]!)
    return `${note}\n${this.csv(rows)}`
  }

  /** A run of messages: around one, forward from one, or in a time range. Else the newest ones. */
  read(query: Range & { around_id?: number; from_id?: number; limit: number }) {
    const { around_id, from_id, limit } = query
    let [from, to] = this.window(query)
    if (around_id !== undefined) from = Math.max(0, this.index(around_id) - Math.floor(limit / 2))
    else if (from_id !== undefined) from = Math.max(from, this.index(from_id))
    const people = this.senders(query.person)
    const all = this.rows.slice(from, to).filter(row => !people || people.has(row.sender))
    const forward = around_id !== undefined || from_id !== undefined || !!query.after
    const rows = forward ? all.slice(0, limit) : all.slice(-limit)
    if (!rows.length) return 'No messages there.'
    const next = forward ? all[limit] : undefined
    const note = next
      ? `${rows.length} of ${all.length} messages. Continue with from_id ${next.id}.`
      : `${rows.length} messages. The log has ${this.position.get(rows[0]!.id)} older than the first one.`
    return `${note}\n${this.csv(rows)}`
  }

  count(query: Range & { terms?: string[]; by: 'person' | 'day' | 'hour' }) {
    const [from, to] = this.window(query)
    const people = this.senders(query.person)
    const terms = (query.terms ?? []).map(fold).filter(term => term.trim())
    const rows = this.rows
      .slice(from, to)
      .filter(row => !people || people.has(row.sender))
      .filter(row => !terms.length || terms.some(term => fold(row.text).includes(term)))
    const table = this.tally(rows, query.by)
    if (query.by === 'person') table.sort((a, b) => b[1] - a[1])
    return `${rows.length} messages.\n${toCsv([query.by, 'messages'], table)}`
  }

  private tally(rows: LogRow[], by: 'person' | 'day' | 'hour') {
    const counts = new Map<string, number>()
    for (const row of rows) {
      const key =
        by === 'person'
          ? this.name(row.sender)
          : by === 'day'
            ? this.at(row.ts).slice(0, 10)
            : `${this.at(row.ts).slice(11, 13)}:00`
      counts.set(key, (counts.get(key) ?? 0) + 1)
    }
    const table = [...counts]
    return by === 'hour' ? table.sort((a, b) => a[0].localeCompare(b[0])) : table
  }

  private csv(rows: LogRow[]) {
    return toCsv(
      ['id', 'time', 'name', 'reply_to', 'text'],
      rows.map(row => [
        row.id,
        this.at(row.ts),
        this.name(row.sender),
        row.reply_to,
        row.text.length > MAX_TEXT ? `${row.text.slice(0, MAX_TEXT)}...` : row.text,
      ]),
    )
  }

  private index(id: number) {
    const index = this.position.get(id)
    if (index === undefined) throw new ToolError(`no message has id ${id}`)
    return index
  }

  /** Local wall times sort as text, so a date needs no time zone maths. */
  private window({ after, before }: Range): [number, number] {
    for (const time of [after, before]) {
      if (time && !/^\d{4}-\d\d-\d\d( \d\d:\d\d)?$/.test(time)) {
        throw new ToolError(`"${time}" is not YYYY-MM-DD or YYYY-MM-DD HH:MM`)
      }
    }
    return [after ? this.firstAt(after) : 0, before ? this.firstAt(before) : this.rows.length]
  }

  private firstAt(time: string) {
    let low = 0
    let high = this.rows.length
    while (low < high) {
      const middle = (low + high) >> 1
      if (this.at(this.rows[middle]!.ts) < time) low = middle + 1
      else high = middle
    }
    return low
  }

  /** People whose nickname, full name or username matches, exactly if possible. */
  private senders(wanted: string | undefined) {
    if (!wanted?.trim()) return null
    const name = fold(wanted.trim().replace(/^@/, ''))
    const all = [...this.people.values()].map(person => ({
      fbid: person.fbid,
      names: namesOf(person).map(fold),
    }))
    const exact = all.filter(person => person.names.includes(name))
    const found = exact.length
      ? exact
      : all.filter(person => person.names.some(n => n.includes(name)))
    if (!found.length) {
      throw new ToolError(
        `nobody is called "${wanted}". People: ${[...this.people.keys()].map(id => this.name(id)).join(', ')}`,
      )
    }
    return new Set(found.map(person => person.fbid))
  }
}
