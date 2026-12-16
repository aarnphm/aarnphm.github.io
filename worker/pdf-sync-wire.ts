import { isRecord } from './type-guards'

export const MAX_BODY_BYTES = 512 * 1024
export const MAX_ROOM_BYTES = 16 * 1024 * 1024
export const MAX_READ_LIMIT = 500
// A 512 KiB body is 699,051 base64url characters; pub, sig and upto add under 1 KiB.
const MAX_REQUEST_CHARS = 704 * 1024
const BASE64URL = /^[A-Za-z0-9_-]*$/
const DECIMAL = /^\d{1,15}$/

export class RelayError extends Error {
  constructor(
    readonly status: 400 | 403 | 404 | 413,
    message: string,
  ) {
    super(message)
  }
}

export type SignedWrite = { body: Uint8Array<ArrayBuffer>; pub: string; upto: number }

export function fromBase64Url(text: string): Uint8Array<ArrayBuffer> | null {
  if (!BASE64URL.test(text) || text.length % 4 === 1) return null
  const padded =
    text.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (text.length % 4)) % 4)
  const binary = atob(padded)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)
  return bytes
}

export function toBase64Url(bytes: Uint8Array): string {
  let binary = ''
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

export function readQueryInt(url: URL, name: string, fallback: number, min: number, max: number) {
  const raw = url.searchParams.get(name)
  if (raw === null) return fallback
  const value = DECIMAL.test(raw) ? Number(raw) : Number.NaN
  if (!(value >= min && value <= max)) throw new RelayError(400, `${name} must be ${min}..${max}`)
  return value
}

function decodeField(record: Record<string, unknown>, name: string, length?: number) {
  const raw = record[name]
  const bytes = typeof raw === 'string' ? fromBase64Url(raw) : null
  if (!bytes || (length !== undefined && bytes.length !== length)) {
    throw new RelayError(
      400,
      length ? `${name} must be ${length} bytes of base64url` : `bad ${name}`,
    )
  }
  return bytes
}

type Ed25519Algorithm = { name: string; namedCurve?: string }

// workerd names Ed25519 `Ed25519` (WebCrypto) and, on older runtimes, `NODE-ED25519`.
const ED25519_ALGORITHMS: Ed25519Algorithm[] = [
  { name: 'Ed25519' },
  { name: 'NODE-ED25519', namedCurve: 'NODE-ED25519' },
]
let ed25519: Ed25519Algorithm | null = null

async function importPublicKey(raw: Uint8Array<ArrayBuffer>) {
  const candidates = ed25519 ? [ed25519] : ED25519_ALGORITHMS
  for (const algorithm of candidates) {
    try {
      const key = await crypto.subtle.importKey('raw', raw, algorithm, false, ['verify'])
      ed25519 = algorithm
      return { key, algorithm }
    } catch (error) {
      if (!(error instanceof Error) || error.name !== 'NotSupportedError') return null
    }
  }
  return null
}

async function verifySignature(
  pub: Uint8Array<ArrayBuffer>,
  sig: Uint8Array<ArrayBuffer>,
  prefix: string,
  body: Uint8Array<ArrayBuffer>,
) {
  const imported = await importPublicKey(pub)
  if (!imported) return false
  const head = new TextEncoder().encode(prefix)
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', body))
  const message = new Uint8Array(head.length + digest.length)
  message.set(head)
  message.set(digest, head.length)
  try {
    return await crypto.subtle.verify(imported.algorithm, imported.key, sig, message)
  } catch {
    return false
  }
}

/** Parses `{ body, pub, sig }` (plus `upto` for compaction) and checks the write-key signature. */
export async function readSignedWrite(
  request: Request,
  room: string,
  kind: 'append' | 'compact',
): Promise<SignedWrite> {
  const declared = Number(request.headers.get('Content-Length') ?? 0)
  if (declared > MAX_REQUEST_CHARS) throw new RelayError(413, 'body too large')
  const text = await request.text()
  if (text.length > MAX_REQUEST_CHARS) throw new RelayError(413, 'body too large')
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    throw new RelayError(400, 'body must be JSON')
  }
  if (!isRecord(parsed)) throw new RelayError(400, 'body must be a JSON object')
  const body = decodeField(parsed, 'body')
  if (body.length === 0) throw new RelayError(400, 'body is empty')
  if (body.length > MAX_BODY_BYTES) throw new RelayError(413, 'body too large')
  const pub = decodeField(parsed, 'pub', 32)
  const sig = decodeField(parsed, 'sig', 64)
  let upto = 0
  let prefix = `vim-pdf/append\n${room}\n`
  if (kind === 'compact') {
    upto = typeof parsed['upto'] === 'number' ? parsed['upto'] : Number.NaN
    if (!Number.isSafeInteger(upto) || upto < 1) throw new RelayError(400, 'upto must be a seq')
    prefix = `vim-pdf/compact\n${room}\n${upto}\n`
  }
  if (!(await verifySignature(pub, sig, prefix, body))) {
    throw new RelayError(403, 'bad signature')
  }
  return { body, pub: toBase64Url(pub), upto }
}
