import { linksIn } from '../answer/links'
import { type Clock, toCsv } from '../text'
import { ToolError } from '../tool'
import { displayName, type Person } from './people'
import { fold, Vocabulary } from './similar'

export type LogRow = {
  id: number
  ts: number
  sender: string
  text: string
  reply_to: number | null
  /** The bot wrote it, or it was written to the bot. */
  withBot: boolean
}

const MAX_TEXT = 600
const DAYS = 30
const MAX_SPELLINGS = 6

/** The whole chat, oldest first, as the tables an answer starts with and the text the memory learns from. */
export class ChatLog {
  private people: Map<string, Person>
  private index: { folded: string[]; vocabulary: Vocabulary } | null = null
  private position: Map<number, number>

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
    const counts = new Map<string, number>()
    for (const row of this.rows) {
      const day = this.at(row.ts).slice(0, 10)
      counts.set(day, (counts.get(day) ?? 0) + 1)
    }
    return toCsv(['day', 'messages'], [...counts].slice(-DAYS))
  }

  /** Messages from one moment to another, both included. */
  span(from: number, to: number) {
    return this.csv(this.rows.filter(row => row.ts >= from && row.ts <= to))
  }

  countFrom(fbid: string, since: number) {
    return this.rows.filter(row => row.sender === fbid && row.ts > since).length
  }

  /** Whether any of someone's newest messages has an emoji. */
  usedEmoji(fbid: string, messages: number) {
    const theirs = this.rows.filter(row => row.sender === fbid).slice(-messages)
    return theirs.some(row => /\p{RGI_Emoji}/v.test(row.text))
  }

  /** Someone's newest messages, each with the one before it and the one it answers. */
  aroundPerson(fbid: string, limit: number) {
    const wanted = new Set<number>()
    const theirs = this.rows.flatMap((row, i) => (row.sender === fbid ? [i] : []))
    for (const i of theirs.slice(-limit)) {
      const { reply_to } = this.rows[i]!
      const answered = reply_to === null ? undefined : this.position.get(reply_to)
      for (const at of [answered, i - 1, i]) if (at !== undefined && at >= 0) wanted.add(at)
    }
    return this.csv([...wanted].sort((a, b) => a - b).map(i => this.rows[i]!))
  }

  /** The newest messages with any of the terms or something spelled like it. */
  search(terms: string[], context: number, limit: number) {
    const wanted = terms.map(fold).filter(term => term.trim())
    if (!wanted.length) throw new ToolError('terms is empty')
    if (!this.index) {
      const folded = this.rows.map(row => fold(row.text))
      this.index = { folded, vocabulary: new Vocabulary(folded) }
    }
    const { folded, vocabulary } = this.index
    const hits = new Set<number>()
    const found = wanted.map(term => {
      const spellings = vocabulary.spellings(term)
      const counts = spellings.map(() => 0)
      folded.forEach((text, i) => {
        const at = spellings.findIndex(spelling => text.includes(spelling))
        if (at < 0) return
        counts[at]!++
        hits.add(i)
      })
      const others = spellings.filter((_, s) => s && counts[s]).slice(0, MAX_SPELLINGS)
      const total = counts.reduce((sum, n) => sum + n, 0)
      return `${term}: ${total}${others.length ? ` (with ${others.join(', ')})` : ''}`
    })
    const all = [...hits].sort((a, b) => a - b)
    const shown = all.slice(-limit)
    const more = all.length > shown.length ? ` Only the newest ${shown.length} are shown.` : ''
    const note = `${all.length} messages. ${found.join('; ')}.${more}`
    if (!all.length) return note
    const around = new Set(
      shown.flatMap(hit => Array.from({ length: 2 * context + 1 }, (_, k) => hit - context + k)),
    )
    const rows = [...around].sort((a, b) => a - b).flatMap(i => this.rows[i] ?? [])
    return `${note}\n${this.csv(rows)}`
  }

  recentCsv(limit: number) {
    return this.csv(this.rows.slice(-limit))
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
}
