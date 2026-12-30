import type { Store } from '../chat/store'
import type { Thread } from './data'
import { findTags } from '../chat/commands'
import { warn } from '../events'
import { type InstagramClient, RejectedError } from './client'

const MAX_TRIES = 5
const PHOTO_TRIES = 2

/** One message of a reply. With a picture, the text is what is sent if the picture cannot be. */
export type Part = { text: string; image?: Uint8Array }
type Row = {
  message_id: string
  idx: number
  send_id: string
  text: string
  image: ArrayBuffer | null
  tries: number
  tried_at: number | null
}

/** Instagram's client-chosen message id: milliseconds in the high bits, random in the low 22. */
function newSendId() {
  const low = crypto.getRandomValues(new Uint32Array(1))[0]! & 0x3fffff
  return ((BigInt(Date.now()) << 22n) | BigInt(low)).toString()
}

/** Replies that are owed to the chat. They are saved first, so a crash resumes instead of re-asking. */
export class Outbox {
  private sql: SqlStorage

  constructor(
    private storage: DurableObjectStorage,
    private store: Store,
    /** Between the parts of a long answer, so that people can read along. */
    private pauseMs: number,
  ) {
    this.sql = storage.sql
    this.sql.exec(`CREATE TABLE IF NOT EXISTS outbox (
      message_id TEXT NOT NULL, idx INTEGER NOT NULL, send_id TEXT NOT NULL, text TEXT NOT NULL,
      tries INTEGER NOT NULL DEFAULT 0, tried_at INTEGER, sent_at INTEGER, image BLOB,
      PRIMARY KEY (message_id, idx)
    )`)
  }

  /** Saves the whole reply and closes its job, or neither. It replaces one to an earlier wording. */
  reply(id: string, parts: Part[]) {
    this.storage.transactionSync(() => {
      this.sql.exec('DELETE FROM outbox WHERE message_id = ?', id)
      for (const part of parts) this.add(id, part)
      this.store.closeJob(id, 'done')
    })
  }

  /** Puts one more message after a reply. */
  add(id: string, { text, image }: Part) {
    this.sql.exec(
      `INSERT INTO outbox (message_id, idx, send_id, text, image)
       SELECT ?1, COALESCE(MAX(idx) + 1, 0), ?2, ?3, ?4 FROM outbox WHERE message_id = ?1`,
      id,
      newSendId(),
      text,
      image ?? null,
    )
  }

  waiting() {
    return this.sql
      .exec<Row>(
        `SELECT o.message_id, o.idx, o.send_id, o.text, o.image, o.tries, o.tried_at
         FROM outbox o JOIN jobs j ON j.message_id = o.message_id
         WHERE o.sent_at IS NULL AND j.status = 'done' ORDER BY j.created_at, o.message_id, o.idx`,
      )
      .toArray()
  }

  async flush(instagram: InstagramClient, thread: Thread) {
    for (const [i, row] of this.waiting().entries()) {
      if (i) await new Promise(done => setTimeout(done, this.pauseMs))
      // A send whose response was lost may have reached the chat.
      const text = row.image ? '[photo]' : row.text
      if (row.tried_at && this.store.arrived(thread.viewer.fbid, text, row.tried_at)) {
        this.markSent(row)
        continue
      }
      if (row.tries >= MAX_TRIES) {
        warn(`dropping a reply after ${row.tries} failed sends`)
        this.sql.exec('DELETE FROM outbox WHERE message_id = ? AND sent_at IS NULL', row.message_id)
        return
      }
      if (!row.image || !(await this.sendPhoto(instagram, thread, row))) {
        await this.sendText(instagram, thread, row)
      }
      this.markSent(row)
    }
  }

  /** Sends something at once that is not worth keeping. The answer comes later in any case. */
  async sendNow(instagram: InstagramClient, thread: Thread, replyTo: string, text: string) {
    const tags = findTags(text, thread.users)
    await instagram
      .send(thread.id, { text, replyTo, sendId: newSendId(), tags })
      .catch(error => warn('quick message not sent:', error))
  }

  private async sendText(instagram: InstagramClient, thread: Thread, row: Row) {
    this.markTried(row)
    await instagram.send(thread.id, {
      text: row.text,
      replyTo: this.replyTo(row),
      sendId: row.send_id,
      tags: findTags(row.text, thread.users),
    })
  }

  /** False when Instagram will not take the picture. From then on the row is plain text. */
  private async sendPhoto(instagram: InstagramClient, thread: Thread, row: Row) {
    let reason = 'too many tries'
    if (row.tries < PHOTO_TRIES) {
      try {
        const photo = await instagram.upload(new Uint8Array(row.image!), row.send_id)
        this.markTried(row)
        await instagram.sendPhoto(thread.id, {
          photo,
          replyTo: this.replyTo(row),
          sendId: row.send_id,
        })
        return true
      } catch (error) {
        if (!(error instanceof RejectedError)) throw error
        reason = error.message
      }
    }
    warn('sending a formula as text:', reason)
    this.sql.exec(
      'UPDATE outbox SET image = NULL WHERE message_id = ? AND idx = ?',
      row.message_id,
      row.idx,
    )
    return false
  }

  /** A scheduled task answers no message, and a question can be unsent meanwhile. */
  private replyTo(row: Row) {
    return row.idx === 0 && this.store.has(row.message_id) ? row.message_id : null
  }

  private markTried(row: Row) {
    this.sql.exec(
      'UPDATE outbox SET tries = tries + 1, tried_at = ? WHERE message_id = ? AND idx = ?',
      Date.now(),
      row.message_id,
      row.idx,
    )
  }

  private markSent(row: Row) {
    this.sql.exec(
      'UPDATE outbox SET sent_at = ?, image = NULL WHERE message_id = ? AND idx = ?',
      Date.now(),
      row.message_id,
      row.idx,
    )
  }
}
