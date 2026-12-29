import type { ChatMessage, ChatUser } from './instagram'
import { mentions, type Self } from './commands'
import { displayName, type Person } from './names'

export type StoredMessage = {
  id: string
  ts: number
  sender: string
  kind: ChatMessage['kind']
  text: string
  reply_to: string | null
}
export type TranscriptRow = {
  ts: number
  name: string
  text: string
  reply_name: string | null
  reply_text: string | null
}
export type Job = { message_id: string; attempts: number; next_at: number }
export type OutboxRow = {
  message_id: string
  idx: number
  send_id: string
  text: string
  tries: number
  tried_at: number | null
}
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
CREATE TABLE IF NOT EXISTS outbox (
  message_id TEXT NOT NULL, idx INTEGER NOT NULL, send_id TEXT NOT NULL, text TEXT NOT NULL,
  tries INTEGER NOT NULL DEFAULT 0, tried_at INTEGER, sent_at INTEGER, PRIMARY KEY (message_id, idx)
);
CREATE TABLE IF NOT EXISTS prompts (
  id INTEGER PRIMARY KEY, text TEXT NOT NULL, set_by TEXT NOT NULL, set_at INTEGER NOT NULL
);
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
      // Oldest first, so a reply finds the message it quotes.
      for (const message of messages.toSorted((a, b) => a.ts - b.ts)) {
        const isNew = !this.has(message.id)
        this.sql.exec(
          `INSERT INTO messages (id, ts, sender, kind, text, reply_to) VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT (id) DO UPDATE SET text = excluded.text, edited = 1
           WHERE messages.text <> excluded.text`,
          message.id,
          message.ts,
          message.sender,
          message.kind,
          message.text,
          message.replyTo,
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

  /** Everyone's display name by id. */
  names() {
    const people = this.sql
      .exec<Person & { fbid: string }>(
        `SELECT u.fbid, u.username, u.full_name, n.nickname
         FROM users u LEFT JOIN nicknames n ON n.fbid = u.fbid`,
      )
      .toArray()
    return new Map(people.map(person => [person.fbid, displayName(person)]))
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
  private conversation(until: number, self: Self) {
    const toOrFromBot = (sender: string | null, text: string | null) =>
      sender === self.fbid || mentions(text ?? '', self.username)
    return this.sql
      .exec<{
        ts: number
        sender: string
        text: string
        reply_sender: string | null
        reply_text: string | null
      }>(
        `SELECT m.ts, m.sender, m.text, r.sender AS reply_sender, r.text AS reply_text
         FROM messages m LEFT JOIN messages r ON r.id = m.reply_to
         WHERE m.ts <= ? ORDER BY m.ts, m.id`,
        until,
      )
      .toArray()
      .filter(row => !toOrFromBot(row.sender, row.text) && row.reply_sender !== self.fbid)
      .map(row => (toOrFromBot(null, row.reply_text) ? { ...row, reply_text: null } : row))
  }

  /** The newest rows of the conversation, starting on a multiple of `step` to share a prefix. */
  transcript(until: number, self: Self, keep: number, step: number) {
    const rows = this.conversation(until, self)
    const offset = rows.length <= keep + step ? 0 : Math.floor((rows.length - keep) / step) * step
    const names = this.names()
    return rows
      .slice(offset)
      .map(
        (row): TranscriptRow => ({
          ts: row.ts,
          name: names.get(row.sender) ?? 'someone',
          text: row.text,
          reply_name: names.get(row.reply_sender ?? '') ?? 'someone',
          reply_text: row.reply_text,
        }),
      )
  }

  /** When someone last wrote to the others. Asking the bot something does not count. */
  previousMessageAt(sender: string, before: number, self: Self) {
    const last = this.conversation(before - 1, self).findLast(row => row.sender === sender)
    return last?.ts ?? null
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
    const tables = ['messages', 'users', 'nicknames', 'jobs', 'outbox', 'prompts', 'spend', 'meta']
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

  /** Persists the whole reply before any of it is sent, so a crash resumes instead of re-asking. */
  answerJob(id: string, parts: string[], sendId: () => string) {
    this.storage.transactionSync(() => {
      parts.forEach((text, idx) => {
        this.sql.exec(
          'INSERT INTO outbox (message_id, idx, send_id, text) VALUES (?, ?, ?, ?)',
          id,
          idx,
          sendId(),
          text,
        )
      })
      this.closeJob(id, 'done')
    })
  }

  unsent() {
    return this.sql
      .exec<OutboxRow>(
        `SELECT o.* FROM outbox o JOIN jobs j ON j.message_id = o.message_id
         WHERE o.sent_at IS NULL ORDER BY j.created_at, o.message_id, o.idx`,
      )
      .toArray()
  }

  markTried(row: OutboxRow) {
    this.sql.exec(
      'UPDATE outbox SET tries = tries + 1, tried_at = ? WHERE message_id = ? AND idx = ?',
      Date.now(),
      row.message_id,
      row.idx,
    )
  }

  markSent(row: OutboxRow) {
    this.sql.exec(
      'UPDATE outbox SET sent_at = ? WHERE message_id = ? AND idx = ?',
      Date.now(),
      row.message_id,
      row.idx,
    )
  }

  dropReply(id: string) {
    this.sql.exec('DELETE FROM outbox WHERE message_id = ? AND sent_at IS NULL', id)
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

  addSpend(day: string, usd: number, input: number, cached: number) {
    this.sql.exec(
      `INSERT INTO spend VALUES (?, ?, 1, ?, ?) ON CONFLICT (day) DO UPDATE SET
         usd = usd + excluded.usd, answers = answers + 1,
         input = input + excluded.input, cached = cached + excluded.cached`,
      day,
      usd,
      input,
      cached,
    )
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
