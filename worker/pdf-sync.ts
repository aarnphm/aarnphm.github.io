import { DurableObject } from 'cloudflare:workers'
import {
  MAX_READ_LIMIT,
  MAX_ROOM_BYTES,
  readQueryInt,
  readSignedWrite,
  RelayError,
  type SignedWrite,
  toBase64Url,
} from './pdf-sync-wire'

export type PdfSyncEnv = { PDF_SYNC: DurableObjectNamespace<PdfSyncRoom> }

const ROUTE = /^\/pdf-sync\/([^/]+)\/(log|compact|ws)$/
const ROOM_ID = /^[A-Za-z0-9_-]{22}$/

function errorResponse(status: number, error: string) {
  return Response.json({ error }, { status, headers: { 'Cache-Control': 'no-store' } })
}

/** Routes `/pdf-sync/<room>/...` to the room's Durable Object; null for other paths. */
export function handlePdfSyncRequest(
  request: Request,
  env: PdfSyncEnv,
): Promise<Response> | Response | null {
  const url = new URL(request.url)
  if (!url.pathname.startsWith('/pdf-sync/')) return null
  const room = ROUTE.exec(url.pathname)?.[1]
  if (room === undefined) return errorResponse(404, 'not found')
  if (!ROOM_ID.test(room)) return errorResponse(400, 'room id must be 22 base64url characters')
  return env.PDF_SYNC.get(env.PDF_SYNC.idFromName(room)).fetch(request)
}

/**
 * One sync room: an append-only log of sealed entries plus the room's write public key.
 * It holds no keys and cannot read entries; it checks write signatures, stores, and forwards.
 */
export class PdfSyncRoom extends DurableObject<PdfSyncEnv> {
  private sql: SqlStorage

  constructor(ctx: DurableObjectState, env: PdfSyncEnv) {
    super(ctx, env)
    this.sql = ctx.storage.sql
    this.sql.exec('CREATE TABLE IF NOT EXISTS log (seq INTEGER PRIMARY KEY, body BLOB NOT NULL)')
    this.sql.exec('CREATE TABLE IF NOT EXISTS writer (id INTEGER PRIMARY KEY, pub TEXT NOT NULL)')
  }

  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url)
    const [, room = '', action] = ROUTE.exec(url.pathname) ?? []
    const route = `${request.method} ${action}`
    try {
      if (route === 'GET ws') return this.acceptSocket(request)
      if (route === 'GET log') return Response.json(this.read(url))
      if (route === 'POST log')
        return Response.json(this.append(await readSignedWrite(request, room, 'append')))
      if (route === 'POST compact') {
        return Response.json(this.compact(await readSignedWrite(request, room, 'compact')))
      }
      return errorResponse(404, 'not found')
    } catch (error) {
      if (error instanceof RelayError) return errorResponse(error.status, error.message)
      throw error
    }
  }

  private acceptSocket(request: Request) {
    if (request.headers.get('Upgrade')?.toLowerCase() !== 'websocket') {
      return errorResponse(400, 'expected a websocket upgrade')
    }
    const [client, server] = Object.values(new WebSocketPair())
    this.ctx.acceptWebSocket(server)
    return new Response(null, { status: 101, webSocket: client })
  }

  private read(url: URL) {
    const after = readQueryInt(url, 'after', 0, 0, Number.MAX_SAFE_INTEGER)
    const limit = readQueryInt(url, 'limit', MAX_READ_LIMIT, 1, MAX_READ_LIMIT)
    const rows = this.sql
      .exec<{ seq: number; body: ArrayBuffer }>(
        'SELECT seq, body FROM log WHERE seq > ? ORDER BY seq LIMIT ?',
        after,
        limit,
      )
      .toArray()
    const entries = rows.map(row => ({ seq: row.seq, body: toBase64Url(new Uint8Array(row.body)) }))
    return { entries, head: this.head() }
  }

  // Signature checks await; everything after them runs synchronously in one transaction,
  // so two first writers cannot both claim the room.
  private append(write: SignedWrite) {
    const seq = this.ctx.storage.transactionSync(() => {
      this.checkWriter(write.pub)
      this.checkSize(this.size() + write.body.length)
      const next = this.head() + 1
      this.sql.exec('INSERT INTO log (seq, body) VALUES (?, ?)', next, write.body.buffer)
      this.claimWriter(write.pub)
      return next
    })
    this.broadcast({ type: 'append', seq, body: toBase64Url(write.body) })
    return { seq }
  }

  private compact(write: SignedWrite) {
    const { upto } = write
    this.ctx.storage.transactionSync(() => {
      this.checkWriter(write.pub)
      const first = this.sql
        .exec<{ first: number | null }>('SELECT MIN(seq) AS first FROM log')
        .one()
      if (first.first === null || upto < first.first || upto > this.head()) {
        throw new RelayError(400, 'upto is outside the log')
      }
      const freed = this.sql
        .exec<{ bytes: number }>(
          'SELECT COALESCE(SUM(length(body)), 0) AS bytes FROM log WHERE seq <= ?',
          upto,
        )
        .one().bytes
      this.checkSize(this.size() - freed + write.body.length)
      this.sql.exec('DELETE FROM log WHERE seq <= ?', upto)
      this.sql.exec('INSERT INTO log (seq, body) VALUES (?, ?)', upto, write.body.buffer)
      this.claimWriter(write.pub)
    })
    this.broadcast({ type: 'compact', seq: upto })
    return { seq: upto }
  }

  private head() {
    return this.sql.exec<{ head: number }>('SELECT COALESCE(MAX(seq), 0) AS head FROM log').one()
      .head
  }

  private size() {
    return this.sql
      .exec<{ bytes: number }>('SELECT COALESCE(SUM(length(body)), 0) AS bytes FROM log')
      .one().bytes
  }

  private checkSize(bytes: number) {
    if (bytes > MAX_ROOM_BYTES) throw new RelayError(413, 'room is full; compact it')
  }

  private checkWriter(pub: string) {
    const stored = this.sql
      .exec<{ pub: string }>('SELECT pub FROM writer WHERE id = 1')
      .toArray()[0]
    if (stored && stored.pub !== pub) throw new RelayError(403, 'pub is not the room write key')
  }

  private claimWriter(pub: string) {
    this.sql.exec('INSERT OR IGNORE INTO writer (id, pub) VALUES (1, ?)', pub)
  }

  private broadcast(
    message: { type: 'append'; seq: number; body: string } | { type: 'compact'; seq: number },
  ) {
    const text = JSON.stringify(message)
    for (const socket of this.ctx.getWebSockets()) {
      try {
        socket.send(text)
      } catch {
        // A socket that closed between getWebSockets and send has nothing to deliver to.
      }
    }
  }

  webSocketMessage() {
    // Client frames are ignored: writes go through signed HTTP requests.
  }

  webSocketClose(socket: WebSocket, code: number, reason: string) {
    try {
      socket.close(code === 1005 || code === 1006 ? 1000 : code, reason)
    } catch {
      // Already closed.
    }
  }
}
