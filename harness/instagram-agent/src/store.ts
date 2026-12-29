import type { LogRow } from './chat-log'
import type { Usage } from './gemini'
import { mentions, type Self } from './commands'
import { type ChatMessage, type ChatUser, postCode } from './instagram-data'
import { cleanName, displayName, type Person } from './names'

export type StoredMessage = {
  id: string
  ts: number
  sender: string
  kind: ChatMessage['kind']
  text: string
  reply_to: string | null
}
export type ImportedMessage = { ts: number; name: string; kind: 'text' | 'media'; text: string }
export type Job = { message_id: string; attempts: number; next_at: number }
export type Prompt = { text: string; set_by: string; set_at: number }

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
  text TEXT NOT NULL, reply_to TEXT, edited INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS messages_ts ON messages (ts, id);
CREATE INDEX IF NOT EXISTS messages_sender ON messages (sender, ts);
CREATE TABLE IF NOT EXISTS jobs (
  message_id TEXT PRIMARY KEY, sender TEXT NOT NULL, created_at INTEGER NOT NULL,
  status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, next_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS prompts (
  id INTEGER PRIMARY KEY, text TEXT NOT NULL, set_by TEXT NOT NULL, set_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS answers (at INTEGER NOT NULL, sender TEXT NOT NULL, usd REAL NOT NULL);
CREATE TABLE IF NOT EXISTS spend (
  day TEXT PRIMARY KEY, usd REAL NOT NULL, answers INTEGER NOT NULL,
  input INTEGER NOT NULL, cached INTEGER NOT NULL
);`

/** Everything the agent remembers: who is in the chat, what they wrote, and what it owes them. */
export class Store {
  private sql: SqlStorage

  constructor(private storage: DurableObjectStorage) {
    this.sql = storage.sql
    this.sql.exec(SCHEMA)
    const columns = this.sql.exec<{ name: string }>('PRAGMA table_info(messages)').toArray()
    for (const name of ['files', 'seen']) {
      if (!columns.some(column => column.name === name)) {
        this.sql.exec(`ALTER TABLE messages ADD COLUMN ${name} TEXT`)
      }
    }
  }

  get<T>(key: string): T | null {
    const row = this.sql.exec<{ value: string }>('SELECT value FROM meta WHERE key = ?', key)
    const value = row.toArray()[0]?.value
    return value === undefined ? null : JSON.parse(value)
  }

  set(key: string, value: unknown) {
    this.sql.exec('INSERT OR REPLACE INTO meta VALUES (?, ?)', key, JSON.stringify(value))
  }

  delete(key: string) {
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
   */
  ingest(messages: ChatMessage[], needsAnswer: (message: ChatMessage) => boolean, latest: boolean) {
    if (messages.length === 0) return
    const ids = new Set(messages.map(message => message.id))
    const times = messages.map(message => message.ts)
    this.storage.transactionSync(() => {
      // Oldest first, so a reply finds the message it quotes. Pages arrive newest first, and
      // reversing keeps the order of messages from the same millisecond.
      for (const message of messages.toReversed().toSorted((a, b) => a.ts - b.ts)) {
        const isNew = !this.has(message.id)
        this.sql.exec(
          `INSERT INTO messages (id, ts, sender, kind, text, reply_to, files)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT (id) DO UPDATE SET
             edited = edited OR (kind = 'text' AND text <> excluded.text),
             text = excluded.text, files = excluded.files
           WHERE text <> excluded.text OR files IS NOT excluded.files`,
          message.id,
          message.ts,
          message.sender,
          message.kind,
          message.text,
          message.replyTo,
          message.files.length ? JSON.stringify(message.files) : null,
        )
        if (isNew && needsAnswer(message)) {
          this.sql.exec(
            `INSERT OR IGNORE INTO jobs (message_id, sender, created_at, status, next_at)
             VALUES (?, ?, ?, 'waiting', 0)`,
            message.id,
            message.sender,
            Date.now(),
          )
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
      }
    })
  }

  message(id: string) {
    return this.sql.exec<StoredMessage>('SELECT * FROM messages WHERE id = ?', id).toArray()[0]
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

  /**
   * What people wrote to each other up to `until`, oldest first: the bot's own messages and the
   * ones addressed to it are left out. They stay stored, since replies and retries look them up.
   */
  conversation(until: number, self: Self): LogRow[] {
    const toBot = new Set<number>()
    const rows = this.sql
      .exec<LogRow & { reply_sender: string | null }>(
        `SELECT m.rowid AS id, m.ts, m.sender, r.rowid AS reply_to, r.sender AS reply_sender,
           m.text || COALESCE(' | seen: ' || m.seen, '') AS text
         FROM messages m LEFT JOIN messages r ON r.id = m.reply_to
         WHERE m.ts <= ? ORDER BY m.ts, m.rowid`,
        until,
      )
      .toArray()
    for (const row of rows) {
      const own = row.sender === self.fbid || row.reply_sender === self.fbid
      if (own || mentions(row.text, self.username)) toBot.add(row.id)
    }
    return rows
      .filter(row => !toBot.has(row.id))
      .map(({ id, ts, sender, text, reply_to }) => ({
        id,
        ts,
        sender,
        text,
        reply_to: reply_to !== null && toBot.has(reply_to) ? null : reply_to,
      }))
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
          'INSERT OR IGNORE INTO messages (id, ts, sender, kind, text) VALUES (?, ?, ?, ?, ?)',
          `export:${ts}:${name}:${text.slice(0, 40)}`,
          ts,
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
    const rows = (table: string) =>
      this.sql.exec<{ n: number }>(`SELECT COUNT(*) AS n FROM ${table}`).one().n
    const tables = [
      'messages',
      'users',
      'nicknames',
      'jobs',
      'outbox',
      'prompts',
      'memories',
      'tree',
      'spend',
      'meta',
    ]
    const { oldest } = this.sql
      .exec<{ oldest: number | null }>('SELECT MIN(ts) AS oldest FROM messages')
      .one()
    return {
      bytes: this.sql.databaseSize,
      oldestMessage: oldest,
      rows: Object.fromEntries(tables.map(table => [table, rows(table)])),
    }
  }

  log(username: string | null) {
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

  waitingJobs() {
    return this.sql
      .exec<Job>(
        `SELECT message_id, attempts, next_at FROM jobs WHERE status = 'waiting' ORDER BY created_at`,
      )
      .toArray()
  }

  answersSince(sender: string, since: number) {
    return this.sql
      .exec<{ n: number }>(
        `SELECT COUNT(*) AS n FROM jobs WHERE sender = ? AND created_at > ? AND status = 'done'`,
        sender,
        since,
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

  addSpend(day: string, { usd, input, cached }: Usage) {
    this.sql.exec(
      `INSERT INTO spend VALUES (?, ?, 0, ?, ?) ON CONFLICT (day) DO UPDATE SET
         usd = usd + excluded.usd,
         input = input + excluded.input, cached = cached + excluded.cached`,
      day,
      usd,
      input,
      cached,
    )
  }

  countAnswer(day: string, sender: string, usd: number) {
    this.sql.exec('UPDATE spend SET answers = answers + 1 WHERE day = ?', day)
    this.sql.exec('INSERT INTO answers VALUES (?, ?, ?)', Date.now(), sender, usd)
  }

  /** Totals for every day that starts with `prefix`, such as a month. */
  spendSince(prefix: string) {
    return this.sql
      .exec<{ usd: number; answers: number }>(
        `SELECT COALESCE(SUM(usd), 0) AS usd, COALESCE(SUM(answers), 0) AS answers
         FROM spend WHERE day >= ?`,
        prefix,
      )
      .one()
  }

  answersBySender() {
    return this.sql
      .exec<{ at: number; sender: string }>('SELECT at, sender FROM answers ORDER BY at')
      .toArray()
  }

  spend(day: string) {
    return this.sql
      .exec<{ usd: number; answers: number; input: number; cached: number }>(
        'SELECT usd, answers, input, cached FROM spend WHERE day = ?',
        day,
      )
      .toArray()[0]
  }
}
