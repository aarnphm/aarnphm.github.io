import type { InstagramClient } from './client'
import { record, warn } from '../events'
import {
  ack,
  connectRequest,
  dataFrame,
  type Frame,
  openFrames,
  PING,
  PONG,
  publishRequest,
  readFrames,
  readOperations,
} from './frames'

const PING_MS = 10_000
const SILENT_MS = 40_000
const OPEN_MS = 5_000
/** The dots fade by themselves, so they are renewed while an answer is on its way. */
const TYPING_MS = 5_000
const DELTAS_DOC = '27931342966497053'
/** What can change the log. Reactions and read receipts cannot. */
const CHANGES = /"SlideUQPP(New\w*|AdminText|Edit|Delete)Message"/

type Stream = { send: (payload: Uint8Array) => void; close: () => void }

/**
 * Instagram's live connection. One stream says that the chat changed, so the agent reads it at once.
 * Another shows the typing dots. Both only make the bot faster: when they fail, polling goes on.
 */
export class Live {
  private inbox: Stream | null = null
  private opening = false
  private subscribed = false
  private position: number | null = null
  private failures = 0
  private retryAt = 0
  problem: string | null = null

  constructor(
    private client: () => InstagramClient,
    private changed: () => void,
    private retryMs: number,
  ) {}

  /** Forgets earlier failures, for a new session. */
  reset() {
    this.listen(false)
    this.failures = 0
    this.retryAt = 0
    this.position = null
  }

  get connected() {
    return !!this.inbox
  }

  /** Opens or closes the stream of changes, without waiting for it. */
  listen(wanted: boolean) {
    if (!wanted) return this.inbox?.close()
    if (this.inbox || this.opening || Date.now() < this.retryAt) return
    this.opening = true
    this.subscribe()
      .catch(error => this.lost(String(error)))
      .finally(() => (this.opening = false))
  }

  /** Shows the dots until `work` is done. */
  async typing<T>(threadId: string, work: () => Promise<T>) {
    let stream: Stream | null = null
    let done = false
    const show = (on: boolean) =>
      stream?.send(
        publishRequest(
          '/ig_send_message',
          JSON.stringify({
            action: 'indicate_activity',
            activity_status: on ? 1 : 0,
            client_context: '',
            thread_id: threadId,
          }),
        ),
      )
    this.dots()
      .then(open => {
        stream = open
        if (done) open.close()
        else show(true)
      })
      .catch(error => warn('no typing dots:', error))
    const renew = setInterval(() => show(true), TYPING_MS)
    try {
      return await work()
    } finally {
      done = true
      clearInterval(renew)
      show(false)
      ;(stream as Stream | null)?.close()
    }
  }

  private async dots() {
    const { deviceId } = await this.client().liveIds()
    return this.open('mqttbypass', connectRequest(deviceId), () => {})
  }

  private async subscribe() {
    const client = this.client()
    const { deviceId, appId } = await client.liveIds()
    this.position ??= await client.inboxPosition()
    const query = {
      database: 223,
      last_applied_cursor: JSON.stringify({ seq_id: this.position }),
      sync_params: JSON.stringify({
        user_agent: 'WMI Web',
        snapshot_at_ms: Date.now(),
        prevalidated_graphql_doc_id: DELTAS_DOC,
      }),
      epoch_id: 0,
      version: -3,
      failure_count: this.failures,
    }
    const request = {
      app_id: appId,
      device_id: deviceId,
      payload: JSON.stringify(query),
      request_id: 4 + this.failures,
      type: 2,
    }
    const start = new TextEncoder().encode(JSON.stringify(request))
    this.subscribed = false
    const stream = await this.open(
      'lightspeed',
      start,
      payload => this.receive(payload),
      () => {
        if (this.inbox) this.lost(this.subscribed ? null : 'it ended before it started')
      },
    )
    this.inbox = stream
    record('live', { state: 'connected' })
    // Something may have been written while it was opening.
    this.changed()
  }

  private receive(payload: Uint8Array) {
    const { payload: body } = JSON.parse(new TextDecoder().decode(payload))
    for (const operation of readOperations(Uint8Array.fromBase64(body))) {
      if (operation.type === 'resnapshot' || operation.type === 'failed') {
        this.position = null
        this.lost(`${operation.type}: ${operation.body.replace(/[^\x20-\x7e]/g, '').slice(0, 200)}`)
        return
      }
      if (operation.type === 'subscribed') {
        this.subscribed = true
        this.failures = 0
        this.problem = null
      }
      if (operation.type !== 'delta') continue
      const seen = [...operation.body.matchAll(/"uq_seq_id"\s*:\s*"?(\d+)/g)].map(m => Number(m[1]))
      this.position = Math.max(this.position ?? 0, ...seen)
      if (CHANGES.test(operation.body)) this.changed()
    }
  }

  /** A connection that simply ended is opened again with a read now. A failing one waits longer. */
  private lost(problem: string | null) {
    const { inbox } = this
    this.inbox = null
    inbox?.close()
    record('live', { state: 'closed' })
    if (!problem) return this.changed()
    this.problem = problem
    this.retryAt = Date.now() + this.retryMs * 2 ** Math.min(this.failures++, 5)
    warn('live connection:', problem)
  }

  private async open(
    path: 'lightspeed' | 'mqttbypass',
    start: Uint8Array,
    receive: (payload: Uint8Array) => void,
    closed: () => void = () => {},
  ): Promise<Stream> {
    const socket = await this.client().socket(path)
    const { promise, resolve, reject } = Promise.withResolvers<void>()
    let heard = Date.now()
    let over = false
    const close = (reason = 'closed by Instagram') => {
      if (over) return
      over = true
      clearInterval(ping)
      clearTimeout(slow)
      console.log(`${path}: ${reason}`)
      reject(new Error(`${path}: ${reason}`))
      try {
        socket.close(1000)
      } catch {
        // It is closed already.
      }
      closed()
    }
    const send = (bytes: Uint8Array) => {
      if (!over) socket.send(bytes)
    }
    const handle = (frame: Frame) => {
      if (frame.type === 'ping') send(PONG)
      if (frame.type === 'closed') close()
      if (frame.type === 'open') {
        if (frame.ok) resolve()
        else close('refused')
      }
      if (frame.type !== 'data') return
      receive(frame.payload)
      if (frame.ackId !== null) send(ack(frame.ackId))
    }
    const ping = setInterval(() => {
      if (Date.now() - heard > SILENT_MS) close('went silent')
      else send(PING)
    }, PING_MS)
    const slow = setTimeout(() => close('did not open in time'), OPEN_MS)
    socket.binaryType = 'arraybuffer'
    socket.addEventListener('close', event => close(`closed with ${event.code}`))
    socket.addEventListener('error', () => close('failed'))
    socket.addEventListener('message', event => {
      heard = Date.now()
      if (typeof event.data === 'string') return
      try {
        readFrames(new Uint8Array(event.data as ArrayBuffer)).forEach(handle)
      } catch (error) {
        close(`unreadable: ${error}`)
      }
    })
    socket.accept()
    send(openFrames(start))
    await promise
    clearTimeout(slow)
    return { send: payload => send(dataFrame(payload)), close: () => close('done') }
  }
}
