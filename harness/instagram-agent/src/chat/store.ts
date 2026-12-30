import type { Session } from '../instagram/client'
import { record } from '../events'
import { type ChatMessage, type ChatUser, postCode } from '../instagram/data'
import { type Clock, toCsv } from '../text'
import { ToolError } from '../tool'
import { mentions, type Self } from './commands'
import { ChatLog, type LogRow } from './log'
import { cleanName, displayName, type Person } from './people'

export type StoredMessage = {
  id: string
  ts: number
  sender: string
  kind: ChatMessage['kind']
  text: string
  reply_to: string | null
  edited: number
}
export type ImportedMessage = { ts: number; name: string; kind: 'text' | 'media'; text: string }
export type Job = { message_id: string; attempts: number; next_at: number }
export type Prompt = { text: string; set_by: string; set_at: number }

type Problem = { message: string; at: number }
/** Every single value that is kept between polls. The model can read these, so no secrets here. */
type Meta = {
  state: { mode: 'running' | 'paused' | 'halted'; reason?: string; at: number }
  /** Fingerprint of the cookies the session started from, to notice new ones. */
  seed: string
  self: Self
  startedAt: number
  lastPoll: number
  /** When everything that can still be edited was last read again. */
  swept: number
  failures: number
  lastError: Problem
  answerError: Problem
  lastAnswer: object
  backfill: { cursor: string | null; done: boolean }
  /** How the group talks, when to look again, and what it has read. */
  voice: { text?: string; next: number; until: number }
  /** The page of lasting facts. */
  reference: { text?: string; next: number; until: number }
  treeSize: string
  learnAfter: number
}

const MAX_THREAD = 30
const SCHEMA = `
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS users (
  fbid TEXT PRIMARY KEY, igid TEXT NOT NULL, username TEXT NOT NULL, full_name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS nicknames (
  fbid TEXT PRIMARY KEY, nickname TEXT NOT NULL, set_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY, ts INTEGER NOT NULL, sender TEXT NOT NULL, kind TEXT NOT NULL,
  text TEXT NOT NULL, reply_to TEXT, edited INTEGER NOT NULL DEFAULT 0, files TEXT, seen TEXT
);
CREATE INDEX IF NOT EXISTS messages_ts ON messages (ts, id);
CREATE INDEX IF NOT EXISTS messages_sender ON messages (sender, ts);
CREATE TABLE IF NOT EXISTS jobs (
  message_id TEXT PRIMARY KEY, sender TEXT NOT NULL, created_at INTEGER NOT NULL,
  status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, next_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS prompts (
  id INTEGER PRIMARY KEY, text TEXT NOT NULL, set_by TEXT NOT NULL, set_at INTEGER NOT NULL
);`

/** Rows that one query from the model returns. */
export const MAX_ROWS = 400
const MAX_CELL = 600
/** Thrown to undo everything a query from the model did. */
const UNDO = Symbol('undo')
const quote = (text: string) => `'${text.replaceAll("'", "''")}'`

/** An edit that only changes capitals or spaces is not worth a new answer. */
const plain = (text: string) => text.toLowerCase().replace(/\s+/g, ' ').trim()

/** Who is in the chat, what they wrote, which of it needs an answer, and the bot's own state. */
export class Store {
  private sql: SqlStorage

  constructor(
    private storage: DurableObjectStorage,
    private at: Clock,
  ) {
    this.sql = storage.sql
    this.sql.exec(SCHEMA)
    this.addTimes()
  }

  /** Messages from before they were saved with their local time. */
  private addTimes() {
    const columns = this.sql.exec<{ name: string }>('PRAGMA table_info(messages)').toArray()
    if (columns.some(column => column.name === 'time')) return
    this.storage.transactionSync(() => {
      this.sql.exec("ALTER TABLE messages ADD COLUMN time TEXT NOT NULL DEFAULT ''")
      const rows = this.sql.exec<{ id: number; ts: number }>('SELECT rowid AS id, ts FROM messages')
      for (const { id, ts } of rows.toArray()) {
        this.sql.exec('UPDATE messages SET time = ? WHERE rowid = ?', this.at(ts), id)
      }
    })
  }

  /** The Instagram login. SQL cannot reach this storage, so the model cannot either. */
  session(): Session | null {
    const old = this.sql.exec<{ value: string }>("SELECT value FROM meta WHERE key = 'session'")
    const value = old.toArray()[0]?.value
    if (value) {
      this.saveSession(JSON.parse(value))
      this.sql.exec("DELETE FROM meta WHERE key = 'session'")
    }
    return this.storage.kv.get<Session>('session') ?? null
  }

  saveSession(session: Session) {
    this.storage.kv.put('session', session)
  }

  /** Runs a query from the model on the chat as it was before `until`, and undoes any change. */
  query(sql: string, until: number) {
    const names = [...this.names()].map(([fbid, name]) => `(${quote(fbid)}, ${quote(name)})`)
    let answer = ''
    try {
      this.storage.transactionSync(() => {
        this.sql.exec(`CREATE VIEW chat AS
          WITH people (fbid, name) AS (VALUES ${names.join(', ')})
          SELECT ROW_NUMBER() OVER (ORDER BY m.ts, m.rowid) AS n, m.rowid AS id, m.ts, m.time, COALESCE(p.name, 'someone') AS name,
            r.rowid AS reply_to, m.text || COALESCE(' | seen: ' || m.seen, '') AS text
          FROM messages m LEFT JOIN people p ON p.fbid = m.sender
          LEFT JOIN messages r ON r.id = m.reply_to
          WHERE m.ts < ${Number(until)}`)
        const cursor = this.sql.exec(sql)
        const rows = []
        for (const row of cursor.raw()) {
          if (rows.push(row.map(shorten)) >= MAX_ROWS) break
        }
        const more =
          rows.length >= MAX_ROWS
            ? `\nOnly the first ${MAX_ROWS} rows are shown. Go on after the last n, or narrow it.`
            : ''
        answer = `${rows.length} rows\n${toCsv(cursor.columnNames, rows)}${more}`
        throw UNDO
      })
    } catch (error) {
      if (error !== UNDO)
        throw new ToolError(error instanceof Error ? error.message : String(error))
    }
    return answer
  }

  get<K extends keyof Meta>(key: K): Meta[K] | null {
    const row = this.sql.exec<{ value: string }>('SELECT value FROM meta WHERE key = ?', key)
    const value = row.toArray()[0]?.value
    return value === undefined ? null : JSON.parse(value)
  }

  set<K extends keyof Meta>(key: K, value: Meta[K]) {
    this.sql.exec('INSERT OR REPLACE INTO meta VALUES (?, ?)', key, JSON.stringify(value))
  }

  delete(key: keyof Meta) {
    this.sql.exec('DELETE FROM meta WHERE key = ?', key)
  }

  putUsers(users: ChatUser[]) {
    for (const user of users.filter(user => user.fbid && user.username)) {
      this.sql.exec(
        'INSERT OR REPLACE INTO users VALUES (?, ?, ?, ?)',
        user.fbid,
        user.igid,
        user.username,
        user.fullName,
      )
    }
  }

  has(id: string) {
    return this.sql.exec('SELECT 1 FROM messages WHERE id = ?', id).toArray().length > 0
  }

  count() {
    return this.sql.exec<{ n: number }>('SELECT COUNT(*) AS n FROM messages').one().n
  }

  countSince(ts: number) {
    return this.sql.exec<{ n: number }>('SELECT COUNT(*) AS n FROM messages WHERE ts > ?', ts).one()
      .n
  }

  /** Messages read from Instagram itself, without the ones from an export. */
  countRead() {
    return this.sql
      .exec<{ n: number }>("SELECT COUNT(*) AS n FROM messages WHERE id NOT LIKE 'export:%'")
      .one().n
  }

  /**
   * Saves one unbroken run of messages and queues the ones that need an answer, atomically: a
   * message is never recorded without its job. Stored messages inside the run that Instagram no
   * longer returns were unsent, so they are deleted here too. A `latest` run reaches the present.
   * A question is queued again when its wording changes, so that it gets a new answer.
   */
  ingest(messages: ChatMessage[], needsAnswer: (message: ChatMessage) => boolean, latest: boolean) {
    if (messages.length === 0) return
    const ids = new Set(messages.map(message => message.id))
    const times = messages.map(message => message.ts)
    this.storage.transactionSync(() => {
      // Oldest first, so a reply finds the message it quotes. Pages arrive newest first, and
      // reversing keeps the order of messages from the same millisecond.
      for (const message of messages.toReversed().toSorted((a, b) => a.ts - b.ts)) {
        const before = this.message(message.id)
        const changed = !before || plain(before.text) !== plain(message.text)
        this.sql.exec(
          `INSERT INTO messages (id, ts, time, sender, kind, text, reply_to, files)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT (id) DO UPDATE SET
             edited = edited OR (kind = 'text' AND text <> excluded.text),
             text = excluded.text, files = excluded.files
           WHERE text <> excluded.text OR files IS NOT excluded.files`,
          message.id,
          message.ts,
          this.at(message.ts),
          message.sender,
          message.kind,
          message.text,
          message.replyTo,
          message.files.length ? JSON.stringify(message.files) : null,
        )
        if (!before && latest) record('message', { late: Date.now() - message.ts }, message.id)
        if (before && changed) record('edited', {}, message.id)
        if (changed && needsAnswer(message)) {
          this.addJob(message.id, message.sender)
        }
      }
      const stored = this.sql
        .exec<{ id: string }>(
          'SELECT id FROM messages WHERE ts > ? AND ts < ?',
          Math.min(...times),
          latest ? Number.MAX_SAFE_INTEGER : Math.max(...times),
        )
        .toArray()
      for (const { id } of stored.filter(row => !ids.has(row.id))) {
        this.sql.exec('DELETE FROM messages WHERE id = ?', id)
        record('unsent')
      }
    })
  }

  message(id: string) {
    return this.sql.exec<StoredMessage>('SELECT * FROM messages WHERE id = ?', id).toArray()[0]
  }

  /** A message and what it replies to, up to the start of the thread. */
  thread(id: string) {
    const thread: StoredMessage[] = []
    for (let next: string | null = id; next && thread.length < MAX_THREAD; ) {
      const found = this.message(next)
      if (!found) break
      thread.push(found)
      next = found.reply_to
    }
    return thread
  }

  people() {
    return this.sql
      .exec<Person>(
        `SELECT u.fbid, u.username, u.full_name, n.nickname
         FROM users u LEFT JOIN nicknames n ON n.fbid = u.fbid`,
      )
      .toArray()
  }

  /** What can be opened in a message: its files, or the post it shares. */
  media(rowid: number) {
    const row = this.sql
      .exec<{ kind: string; text: string; files: string | null; seen: string | null }>(
        'SELECT kind, text, files, seen FROM messages WHERE rowid = ?',
        rowid,
      )
      .toArray()[0]
    const files: string[] = row?.files ? JSON.parse(row.files) : []
    const post = row ? postCode(row.text) : null
    return row && (files.length || post) ? { files, post, seen: row.seen } : null
  }

  /** The number `media` takes, for a message that has something to open. */
  mediaId(id: string) {
    const row = this.sql.exec<{ n: number }>('SELECT rowid AS n FROM messages WHERE id = ?', id)
    const rowid = row.toArray()[0]?.n
    return rowid !== undefined && this.media(rowid) ? rowid : null
  }

  /** The message with a photo, video or voice message that was sent at exactly this time. */
  mediaAt(ts: number) {
    const rows = this.sql
      .exec<{ id: number; text: string; seen: string | null }>(
        `SELECT rowid AS id, text, seen FROM messages
         WHERE ts = ? AND text IN ('[photo]', '[photos]', '[video]', '[voice message]')`,
        ts,
      )
      .toArray()
    return rows.length === 1 ? rows[0]! : null
  }

  saveSeen(rowid: number, text: string) {
    this.sql.exec('UPDATE messages SET seen = ? WHERE rowid = ?', text, rowid)
  }

  /** Everyone's display name by id. */
  names() {
    return new Map(this.people().map(person => [person.fbid, displayName(person)]))
  }

  /** Saves a nickname, or removes it when empty. False when someone else already goes by it. */
  saveNickname(fbid: string, nickname: string) {
    if (!nickname) {
      this.sql.exec('DELETE FROM nicknames WHERE fbid = ?', fbid)
      return true
    }
    const wanted = nickname.toLowerCase()
    const usernames = this.sql
      .exec<{ fbid: string; username: string }>('SELECT fbid, username FROM users')
      .toArray()
    const taken =
      [...this.names()].some(([id, name]) => id !== fbid && name.toLowerCase() === wanted) ||
      usernames.some(user => user.fbid !== fbid && user.username.toLowerCase() === wanted)
    if (taken) return false
    this.sql.exec('INSERT OR REPLACE INTO nicknames VALUES (?, ?, ?)', fbid, nickname, Date.now())
    return true
  }

  /** Everything that was said before `until`, oldest first, with the bot's own part marked. */
  chatLog(until: number, self: Self) {
    const rows = this.sql
      .exec<Omit<LogRow, 'withBot'> & { reply_sender: string | null; replied: string | null }>(
        `SELECT m.rowid AS id, m.ts, m.sender, r.rowid AS reply_to, r.sender AS reply_sender,
           r.text AS replied, m.text || COALESCE(' | seen: ' || m.seen, '') AS text
         FROM messages m LEFT JOIN messages r ON r.id = m.reply_to
         WHERE m.ts < ? ORDER BY m.ts, m.rowid`,
        until,
      )
      .toArray()
      .map(({ reply_sender, replied, ...row }) => {
        const own = row.sender === self.fbid || reply_sender === self.fbid
        return { ...row, withBot: own || mentions(`${row.text} ${replied ?? ''}`, self) }
      })
    return new ChatLog(rows, this.people(), this.at)
  }

  /**
   * Adds messages from an Instagram data export that are older than anything read from the chat,
   * so nothing is stored twice. Exports carry display names only, so people are matched by name.
   */
  importHistory(messages: ImportedMessage[]) {
    const { oldest } = this.sql
      .exec<{ oldest: number | null }>(
        "SELECT MIN(ts) AS oldest FROM messages WHERE id NOT LIKE 'export:%'",
      )
      .one()
    const known = new Map<string, string>()
    for (const { fbid, username, full_name } of this.people()) {
      for (const name of [username, full_name, cleanName(full_name)]) {
        if (name) known.set(name.toLowerCase(), fbid)
      }
    }
    const before = this.count()
    this.storage.transactionSync(() => {
      for (const { ts, name, kind, text } of messages) {
        if (oldest !== null && ts >= oldest) continue
        const sender =
          known.get(name.toLowerCase()) ??
          known.get(cleanName(name).toLowerCase()) ??
          `export:${name}`
        if (sender.startsWith('export:')) {
          this.sql.exec('INSERT OR IGNORE INTO users VALUES (?, ?, ?, ?)', sender, '', name, name)
        }
        this.sql.exec(
          'INSERT OR IGNORE INTO messages (id, ts, time, sender, kind, text) VALUES (?, ?, ?, ?, ?, ?)',
          `export:${ts}:${name}:${text.slice(0, 40)}`,
          ts,
          this.at(ts),
          sender,
          kind,
          text,
        )
      }
    })
    return { received: messages.length, added: this.count() - before }
  }

  users() {
    return this.sql
      .exec(
        `SELECT u.username, u.full_name, n.nickname, COUNT(m.id) AS messages, MAX(m.ts) AS last_at
         FROM users u LEFT JOIN messages m ON m.sender = u.fbid
         LEFT JOIN nicknames n ON n.fbid = u.fbid
         GROUP BY u.fbid ORDER BY messages DESC`,
      )
      .toArray()
  }

  sizes() {
    const tables = this.sql
      .exec<{ name: string }>(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE '\\_%' ESCAPE '\\' ORDER BY name",
      )
      .toArray()
    const rows = ({ name }: { name: string }) =>
      this.sql.exec<{ n: number }>(`SELECT COUNT(*) AS n FROM "${name}"`).one().n
    const { oldestMessage } = this.sql
      .exec<{ oldestMessage: number | null }>('SELECT MIN(ts) AS oldestMessage FROM messages')
      .one()
    return {
      bytes: this.sql.databaseSize,
      oldestMessage,
      rows: Object.fromEntries(tables.map(table => [table.name, rows(table)])),
    }
  }

  newest(username: string | null) {
    return this.sql
      .exec(
        `SELECT m.ts, COALESCE(u.username, m.sender) AS user, m.kind, m.text, m.reply_to, m.edited
         FROM messages m LEFT JOIN users u ON u.fbid = m.sender
         WHERE ? IS NULL OR u.username = ? ORDER BY m.ts DESC LIMIT 1000`,
        username,
        username,
      )
      .toArray()
  }

  /** Puts something in line for an answer, also when it was answered before. */
  addJob(id: string, sender: string) {
    this.sql.exec(
      `INSERT INTO jobs (message_id, sender, created_at, status, next_at)
       VALUES (?, ?, ?, 'waiting', 0)
       ON CONFLICT (message_id) DO UPDATE SET created_at = excluded.created_at,
         status = 'waiting', attempts = 0, next_at = 0`,
      id,
      sender,
      Date.now(),
    )
  }

  waitingJobs() {
    return this.sql
      .exec<Job>(
        `SELECT message_id, attempts, next_at FROM jobs WHERE status = 'waiting' ORDER BY created_at`,
      )
      .toArray()
  }

  /** How many questions of theirs were answered, or left out. Scheduled tasks do not count. */
  questionsSince(sender: string, since: number, status: 'done' | 'dropped') {
    return this.sql
      .exec<{ n: number }>(
        `SELECT COUNT(*) AS n FROM jobs WHERE sender = ? AND created_at > ? AND status = ?
           AND message_id NOT LIKE 'task:%'`,
        sender,
        since,
        status,
      )
      .one().n
  }

  retryJob(id: string, nextAt: number) {
    this.sql.exec(
      'UPDATE jobs SET attempts = attempts + 1, next_at = ? WHERE message_id = ?',
      nextAt,
      id,
    )
  }

  closeJob(id: string, status: 'done' | 'dropped') {
    this.sql.exec('UPDATE jobs SET status = ? WHERE message_id = ?', status, id)
  }

  /** True when a send whose response was lost did reach the chat. */
  arrived(self: string, text: string, since: number) {
    return (
      this.sql
        .exec(
          'SELECT 1 FROM messages WHERE sender = ? AND text = ? AND ts >= ?',
          self,
          text,
          since - 60_000,
        )
        .toArray().length > 0
    )
  }

  prompt() {
    const row = this.sql
      .exec<Prompt>('SELECT text, set_by, set_at FROM prompts ORDER BY id DESC LIMIT 1')
      .toArray()[0]
    return row?.text ? row : null
  }

  setPrompt(text: string, setBy: string) {
    this.sql.exec(
      'INSERT INTO prompts (text, set_by, set_at) VALUES (?, ?, ?)',
      text,
      setBy,
      Date.now(),
    )
  }
}

/** One long message must not crowd out the others. */
const shorten = (value: SqlStorageValue) => {
  if (value instanceof ArrayBuffer) return '(binary)'
  return typeof value === 'string' && value.length > MAX_CELL
    ? `${value.slice(0, MAX_CELL)}...`
    : value
}
