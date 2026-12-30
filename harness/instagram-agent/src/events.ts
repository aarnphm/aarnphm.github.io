import type { Store } from './chat/store'

const KEEP = 5000
const PAGE = 500

type Kind =
  | 'started'
  | 'state'
  | 'live'
  | 'persona'
  | 'message'
  | 'edited'
  | 'unsent'
  | 'thinking'
  | 'step'
  | 'tool'
  | 'answer'
  | 'passed'
  | 'skipped'
  | 'reaction'
  | 'problem'

/** The object that runs the bot is the only one, so whoever has something to report can just call. */
let current: Events | null = null

/** From now on, everything that is reported goes here. */
export function recordTo(events: Events) {
  current = events
}

/** Notes what the bot does, for `insta-agent poll`. Text of messages is looked up when it is read. */
export function record(kind: Kind, data: object = {}, messageId: string | null = null) {
  current?.add(kind, data, messageId)
}

/** Something went wrong and the bot goes on. */
export function warn(what: string, detail: unknown = '') {
  const text = `${what} ${String(detail)}`.trim().slice(0, 500)
  console.warn(text)
  record('problem', { problem: text })
}

/** The newest events, in the order they happened. */
export class Events {
  constructor(private sql: SqlStorage) {
    this.sql.exec(`CREATE TABLE IF NOT EXISTS events (
      id INTEGER PRIMARY KEY AUTOINCREMENT, at INTEGER NOT NULL, kind TEXT NOT NULL,
      message_id TEXT, data TEXT NOT NULL
    )`)
  }

  add(kind: Kind, data: object, messageId: string | null) {
    this.sql.exec(
      'INSERT INTO events (at, kind, message_id, data) VALUES (?, ?, ?, ?)',
      Date.now(),
      kind,
      messageId,
      JSON.stringify(data),
    )
    this.sql.exec('DELETE FROM events WHERE id <= (SELECT MAX(id) FROM events) - ?', KEEP)
  }

  /** The next page after an event. An unsent message has no text any more. */
  after(id: number, store: Store) {
    const names = store.names()
    return this.sql
      .exec<{
        id: number
        at: number
        kind: string
        data: string
        sender: string | null
        text: string | null
      }>(
        `SELECT e.id, e.at, e.kind, e.data, m.sender, m.text
         FROM events e LEFT JOIN messages m ON m.id = e.message_id
         WHERE e.id > ? ORDER BY e.id LIMIT ${PAGE}`,
        id,
      )
      .toArray()
      .map(({ data, sender, text, ...event }) => ({
        ...event,
        ...(sender === null ? {} : { name: names.get(sender) ?? sender, text }),
        ...(JSON.parse(data) as object),
      }))
  }
}
