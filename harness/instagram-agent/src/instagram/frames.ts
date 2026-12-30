/**
 * The binary formats of Instagram's live connection: its stream frames, and the little of Thrift and
 * Protobuf that the two streams need. They follow mautrix-meta (see client.ts).
 */

const FRAME = { drain: 3, ping: 9, pong: 10, ack: 12, data: 13, end: 14, open: 15, endReason: 16 }
const NEEDS_ACK = 0x80
/** Each socket carries one stream. */
const STREAM = [0, 0]

const uint16 = (n: number) => [n & 255, n >> 8]
const uint24 = (n: number) => [n & 255, (n >> 8) & 255, n >> 16]

export const PING = Uint8Array.of(FRAME.ping)
export const PONG = Uint8Array.of(FRAME.pong)
export const ack = (id: number) => Uint8Array.of(FRAME.ack, ...STREAM, ...uint24(2), ...uint16(id))

export function dataFrame(payload: Uint8Array, needsAck = false) {
  const head = [FRAME.data, ...STREAM, ...uint24(payload.length + 2), 0, needsAck ? NEEDS_ACK : 0]
  return Uint8Array.of(...head, ...payload)
}

/** Opens the stream with its first payload. */
export const openFrames = (payload: Uint8Array) =>
  Uint8Array.of(FRAME.open, ...STREAM, ...uint24(0), ...dataFrame(payload, true))

export type Frame =
  | { type: 'ping' | 'pong' | 'closed' }
  | { type: 'open'; ok: boolean }
  | { type: 'data'; payload: Uint8Array; ackId: number | null }

/** Reads the frames in one socket message. An unknown one ends it, since its length is unknown. */
export function readFrames(bytes: Uint8Array): Frame[] {
  const frames: Frame[] = []
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length)
  let at = 0
  while (at < bytes.length) {
    const kind = bytes[at]!
    if (kind === FRAME.ping || kind === FRAME.pong) {
      frames.push({ type: kind === FRAME.ping ? 'ping' : 'pong' })
      at += 1
      continue
    }
    const closed = kind === FRAME.drain || kind === FRAME.end || kind === FRAME.endReason
    if (closed || at + 6 > bytes.length) return [...frames, { type: 'closed' }]
    const from = at + 6
    const length = view.getUint16(at + 3, true) + bytes[at + 5]! * 65536
    at = from + length
    if (at > bytes.length) return [...frames, { type: 'closed' }]
    if (kind === FRAME.open) {
      const answer = new TextDecoder().decode(bytes.subarray(from, at))
      frames.push({ type: 'open', ok: /^(200|\{[\s\S]*"code"\s*:\s*200\b[\s\S]*)$/.test(answer) })
    } else if (kind === FRAME.data) {
      const id = view.getUint16(from, true)
      const ackId = id & (NEEDS_ACK << 8) ? id & 0x7fff : null
      frames.push({ type: 'data', payload: bytes.subarray(from + 2, at), ackId })
    } else if (kind !== FRAME.ack) {
      return frames
    }
  }
  return frames
}

const utf8 = (text: string) => new TextEncoder().encode(text)

function varint(n: number) {
  const bytes = []
  for (; n > 127; n >>>= 7) bytes.push((n & 127) | 128)
  return [...bytes, n]
}

/** Thrift compact protocol. A field starts with its distance from the last one, then its type. */
const text = (value: string) => {
  const bytes = utf8(value)
  return [0x18, ...varint(bytes.length), ...bytes]
}
const ZERO = [0x16, 0]
const NO_TOPICS = [0x1c, 0x19, 0x08, 0]

/** RequestPayload.connectRequest: session 0, no capabilities, the device, and no topics. */
export const connectRequest = (deviceId: string) =>
  Uint8Array.of(
    0x1c,
    ...ZERO,
    ...ZERO,
    ...text(''),
    ...text(deviceId),
    ...text(''),
    ...NO_TOPICS,
    0,
    0,
  )

/** RequestPayload.publishRequest. */
export const publishRequest = (topic: string, payload: string) =>
  Uint8Array.of(0x2c, ...text(payload), ...text(topic), 0, 0)

const OPERATIONS = ['subscribed', 'resnapshot', 'delta', 'noop', 'failed'] as const
export type Operation = { type: (typeof OPERATIONS)[number]; body: string }

/** LSResponse.operations. A delta's body holds JSON, which is searched as text. */
export function readOperations(bytes: Uint8Array): Operation[] {
  return [...fields(bytes)]
    .filter(field => field.id === 2)
    .flatMap(field => [...fields(field.bytes)])
    .filter(field => OPERATIONS[field.id - 1])
    .map(({ id, bytes: body }) => ({
      type: OPERATIONS[id - 1]!,
      body: new TextDecoder().decode(body),
    }))
}

function* fields(bytes: Uint8Array) {
  let at = 0
  const number = () => {
    let value = 0
    for (let shift = 1; at < bytes.length; shift *= 128) {
      const byte = bytes[at++]!
      value += (byte & 127) * shift
      if (byte < 128) break
    }
    return value
  }
  while (at < bytes.length) {
    const tag = number()
    const wire = tag & 7
    if (wire === 0) number()
    else if (wire === 2) {
      const length = number()
      yield { id: tag >> 3, bytes: bytes.subarray(at, at + length) }
      at += length
    } else return
  }
}
