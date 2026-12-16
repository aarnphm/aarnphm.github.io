// E2E replay for the vim-pdf sync relay (worker/pdf-sync.ts) over real HTTP and WebSocket.
// Run from the repository root: bun docs/verification/pdf-sync/replay.ts
// PDF_SYNC_RELAY=http://127.0.0.1:8791 tests a relay that is already running instead.
import { spawn } from 'node:child_process'
import {
  createCipheriv,
  createHash,
  createPrivateKey,
  createPublicKey,
  createDecipheriv,
  hkdfSync,
  randomBytes,
  sign,
  verify,
  type KeyObject,
} from 'node:crypto'
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

const artifacts = path.join(import.meta.dir, 'artifacts')
mkdirSync(artifacts, { recursive: true })
const port = Number(process.env.PDF_SYNC_E2E_PORT ?? 8792)
const persist = mkdtempSync(path.join(tmpdir(), 'pdf-sync-e2e-'))
const devCommand = [
  'pnpm',
  'exec',
  'wrangler',
  'dev',
  '-c',
  'worker/pdf-sync.dev.toml',
  '--port',
  String(port),
  '--local',
  '--persist-to',
  persist,
]
const relay = process.env.PDF_SYNC_RELAY ?? `http://127.0.0.1:${port}`
const lines: string[] = []
const log = (line: string) => {
  lines.push(line)
  console.log(line)
}
let passed = 0
let failed = 0
function check(name: string, ok: boolean, detail: unknown = '') {
  if (ok) passed++
  else failed++
  log(`${ok ? 'PASS' : 'FAIL'} ${name}${detail === '' ? '' : ` :: ${JSON.stringify(detail)}`}`)
}

const b64u = (bytes: Uint8Array) => Buffer.from(bytes).toString('base64url')
const fromB64u = (text: string) => new Uint8Array(Buffer.from(text, 'base64url'))
const sha256 = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest()
const hkdf = (secret: Uint8Array, info: string, length = 32) =>
  new Uint8Array(hkdfSync('sha256', secret, new Uint8Array(0), info, length))
const signed = (key: KeyObject, prefix: string, body: Uint8Array) =>
  new Uint8Array(sign(null, Buffer.concat([Buffer.from(prefix, 'utf8'), sha256(body)]), key))

function ed25519(seed: Uint8Array) {
  const pkcs8 = Buffer.concat([Buffer.from('302e020100300506032b657004220420', 'hex'), seed])
  const privateKey = createPrivateKey({ key: pkcs8, format: 'der', type: 'pkcs8' })
  const spki = createPublicKey(privateKey).export({ format: 'der', type: 'spki' })
  return { privateKey, pub: new Uint8Array(spki.subarray(12)) }
}

// One writer's view of a room, derived from R exactly as index.md "### Secrets" says.
function room() {
  const secret = randomBytes(32)
  const id = b64u(hkdf(secret, 'vim-pdf/id').subarray(0, 16))
  const write = ed25519(hkdf(secret, 'vim-pdf/write'))
  return { id, contentKey: hkdf(secret, 'vim-pdf/enc'), write }
}
type Room = ReturnType<typeof room>
const device = ed25519(randomBytes(32))

function seal(r: Room, update: Uint8Array) {
  const sig = signed(device.privateKey, `vim-pdf/update\n${r.id}\n`, update)
  const plaintext = JSON.stringify({
    v: 1,
    author: b64u(device.pub),
    sig: b64u(sig),
    update: b64u(update),
  })
  const nonce = randomBytes(12)
  const cipher = createCipheriv('aes-256-gcm', r.contentKey, nonce)
  cipher.setAAD(Buffer.from(r.id, 'utf8'))
  const sealed = Buffer.concat([
    cipher.update(plaintext, 'utf8'),
    cipher.final(),
    cipher.getAuthTag(),
  ])
  return new Uint8Array(Buffer.concat([nonce, sealed]))
}

function open(r: Room, body: Uint8Array) {
  const decipher = createDecipheriv('aes-256-gcm', r.contentKey, body.subarray(0, 12))
  decipher.setAAD(Buffer.from(r.id, 'utf8'))
  decipher.setAuthTag(body.subarray(body.length - 16))
  const text = Buffer.concat([
    decipher.update(body.subarray(12, body.length - 16)),
    decipher.final(),
  ])
  const entry = JSON.parse(text.toString('utf8'))
  const update = fromB64u(entry.update)
  const message = Buffer.concat([Buffer.from(`vim-pdf/update\n${r.id}\n`), sha256(update)])
  const author = createPublicKey({
    key: Buffer.concat([Buffer.from('302a300506032b6570032100', 'hex'), fromB64u(entry.author)]),
    format: 'der',
    type: 'spki',
  })
  return { update, ok: verify(null, message, author, fromB64u(entry.sig)) }
}

async function call(method: string, pathname: string, payload?: unknown) {
  const response = await fetch(`${relay}${pathname}`, {
    method,
    headers: payload ? { 'Content-Type': 'application/json' } : {},
    body: payload ? JSON.stringify(payload) : undefined,
  })
  return { status: response.status, json: (await response.json()) as any }
}

const appendPayload = (r: Room, body: Uint8Array, key = r.write) => ({
  body: b64u(body),
  pub: b64u(key.pub),
  sig: b64u(signed(key.privateKey, `vim-pdf/append\n${r.id}\n`, body)),
})
const compactPayload = (r: Room, upto: number, body: Uint8Array) => ({
  upto,
  body: b64u(body),
  pub: b64u(r.write.pub),
  sig: b64u(signed(r.write.privateKey, `vim-pdf/compact\n${r.id}\n${upto}\n`, body)),
})

function listen(r: Room) {
  const frames: any[] = []
  const socket = new WebSocket(`${relay.replace(/^http/, 'ws')}/pdf-sync/${r.id}/ws`)
  const opened = new Promise<void>((resolve, reject) => {
    socket.onopen = () => resolve()
    socket.onerror = () => reject(new Error('websocket failed'))
  })
  socket.onmessage = event => frames.push(JSON.parse(String(event.data)))
  return { frames, socket, opened }
}

async function waitForRelay() {
  const probe = `${relay}/pdf-sync/${'A'.repeat(22)}/log`
  for (let attempt = 0; attempt < 120; attempt++) {
    try {
      if ((await fetch(probe)).status === 200) return
    } catch {}
    await Bun.sleep(500)
  }
  throw new Error(`relay at ${relay} did not answer`)
}

async function scenario() {
  const r = room()
  log(`room ${r.id} write pub ${b64u(r.write.pub)} device ${b64u(device.pub)}`)

  for (const bad of ['short', `${'A'.repeat(21)}*`, 'A'.repeat(23)]) {
    const res = await call('GET', `/pdf-sync/${encodeURIComponent(bad)}/log`)
    check(
      `invalid room id ${JSON.stringify(bad)} -> 400`,
      res.status === 400 && !!res.json.error,
      res,
    )
  }
  const unknown = await call('GET', `/pdf-sync/${r.id}/nope`)
  check('unknown route -> 404 { error }', unknown.status === 404 && !!unknown.json.error, unknown)

  const empty = await call('GET', `/pdf-sync/${r.id}/log`)
  check(
    'empty room reads head 0',
    empty.status === 200 && empty.json.head === 0 && empty.json.entries.length === 0,
    empty.json,
  )

  const first = listen(r)
  const second = listen(r)
  await Promise.all([first.opened, second.opened])

  const updates = [1, 2, 3].map(() => randomBytes(200))
  const bodies = updates.map(update => seal(r, update))
  const stranger = ed25519(randomBytes(32))
  const forged = await call('POST', `/pdf-sync/${r.id}/log`, {
    ...appendPayload(r, bodies[0]),
    sig: b64u(randomBytes(64)),
  })
  check('bad signature on an unclaimed room -> 403', forged.status === 403, forged)

  const seqs: number[] = []
  for (const body of bodies)
    seqs.push((await call('POST', `/pdf-sync/${r.id}/log`, appendPayload(r, body))).json.seq)
  check('appends get seq 1, 2, 3', JSON.stringify(seqs) === '[1,2,3]', seqs)

  const wrongPub = await call(
    'POST',
    `/pdf-sync/${r.id}/log`,
    appendPayload(r, bodies[0], stranger),
  )
  check(
    'validly signed append under another pub -> 403 (TOFU pub kept)',
    wrongPub.status === 403,
    wrongPub,
  )
  const badSig = await call('POST', `/pdf-sync/${r.id}/log`, {
    ...appendPayload(r, bodies[0]),
    body: b64u(bodies[1]),
  })
  check('room pub with a signature over another body -> 403', badSig.status === 403, badSig)
  const crossKind = await call('POST', `/pdf-sync/${r.id}/compact`, {
    ...appendPayload(r, bodies[0]),
    upto: 1,
  })
  check('append signature replayed as compact -> 403', crossKind.status === 403, crossKind)
  const otherRoom = room()
  const replayed = await call('POST', `/pdf-sync/${otherRoom.id}/log`, appendPayload(r, bodies[0]))
  check('append signature replayed into another room -> 403', replayed.status === 403, replayed)

  const all = await call('GET', `/pdf-sync/${r.id}/log?after=0`)
  check(
    'read after=0 returns 1..3 ascending with head 3',
    JSON.stringify(all.json.entries.map((e: any) => e.seq)) === '[1,2,3]' && all.json.head === 3,
    all.json.head,
  )
  const opened = all.json.entries.map((e: any) => open(r, fromB64u(e.body)))
  check(
    'bodies round-trip: decrypt + device signature + same update',
    opened.every((o: any, i: number) => o.ok && Buffer.from(o.update).equals(updates[i])),
  )
  const page = await call('GET', `/pdf-sync/${r.id}/log?after=1&limit=1`)
  check(
    'read after=1 limit=1 returns only seq 2, head 3',
    page.json.entries.length === 1 && page.json.entries[0].seq === 2 && page.json.head === 3,
    page.json.entries.map((e: any) => e.seq),
  )
  const tail = await call('GET', `/pdf-sync/${r.id}/log?after=3`)
  check(
    'read after=head returns no entries',
    tail.json.entries.length === 0 && tail.json.head === 3,
    tail.json,
  )
  for (const query of ['after=-1', 'after=x', 'limit=0', 'limit=501', 'limit=1.5']) {
    const res = await call('GET', `/pdf-sync/${r.id}/log?${query}`)
    check(`read ${query} -> 400`, res.status === 400, res)
  }
  const max = await call('GET', `/pdf-sync/${r.id}/log?limit=500`)
  check('read limit=500 accepted', max.status === 200, max.status)

  const snapshot = seal(r, randomBytes(300))
  const tooHigh = await call('POST', `/pdf-sync/${r.id}/compact`, compactPayload(r, 4, snapshot))
  check('compact upto > head -> 400', tooHigh.status === 400, tooHigh)
  const compacted = await call('POST', `/pdf-sync/${r.id}/compact`, compactPayload(r, 2, snapshot))
  check(
    'compact upto=2 answers { seq: 2 }',
    compacted.status === 200 && compacted.json.seq === 2,
    compacted,
  )
  const afterCompact = await call('GET', `/pdf-sync/${r.id}/log`)
  check(
    'log after compaction holds seq 2 (snapshot) and 3',
    JSON.stringify(afterCompact.json.entries.map((e: any) => e.seq)) === '[2,3]' &&
      afterCompact.json.entries[0].body === b64u(snapshot),
    afterCompact.json.entries.map((e: any) => e.seq),
  )
  const belowStart = await call('POST', `/pdf-sync/${r.id}/compact`, compactPayload(r, 1, snapshot))
  check('compact upto below the log start -> 400', belowStart.status === 400, belowStart)
  const next = await call(
    'POST',
    `/pdf-sync/${r.id}/log`,
    appendPayload(r, seal(r, randomBytes(50))),
  )
  check('append after compaction gets seq 4', next.json.seq === 4, next)
  const full = await call('POST', `/pdf-sync/${r.id}/compact`, compactPayload(r, 4, snapshot))
  const one = await call('GET', `/pdf-sync/${r.id}/log`)
  check(
    'compact upto=head leaves one entry at head',
    full.json.seq === 4 &&
      JSON.stringify(one.json.entries.map((e: any) => e.seq)) === '[4]' &&
      one.json.head === 4,
    one.json.entries.map((e: any) => e.seq),
  )
  const afterFull = await call(
    'POST',
    `/pdf-sync/${r.id}/log`,
    appendPayload(r, seal(r, randomBytes(50))),
  )
  check('append after full compaction gets seq 5', afterFull.json.seq === 5, afterFull)

  await Bun.sleep(300)
  const expected = [
    'append:1',
    'append:2',
    'append:3',
    'compact:2',
    'append:4',
    'compact:4',
    'append:5',
  ]
  for (const [name, listener] of [
    ['socket 1', first],
    ['socket 2', second],
  ] as const) {
    const got = listener.frames.map(f => `${f.type}:${f.seq}`)
    check(
      `${name} received append and compact frames in order`,
      JSON.stringify(got) === JSON.stringify(expected),
      got,
    )
  }
  check(
    'append frames carry the stored body',
    first.frames
      .filter(f => f.type === 'append')
      .slice(0, 3)
      .every((f, i) => f.body === b64u(bodies[i])),
  )
  check(
    'compact frames carry only type and seq',
    first.frames
      .filter(f => f.type === 'compact')
      .every(f => Object.keys(f).sort().join() === 'seq,type'),
  )
  first.socket.send('ignored client frame')
  await Bun.sleep(100)
  check('client frames are ignored (socket stays open)', first.socket.readyState === WebSocket.OPEN)
  first.socket.close()
  second.socket.close()
  const plain = await call('GET', `/pdf-sync/${r.id}/ws`)
  check('ws route without upgrade -> 400', plain.status === 400, plain)
}

async function limits() {
  const r = room()
  log(`size room ${r.id}`)
  const oversized = await call(
    'POST',
    `/pdf-sync/${r.id}/log`,
    appendPayload(r, randomBytes(512 * 1024 + 1)),
  )
  check('body of 512 KiB + 1 -> 413', oversized.status === 413, oversized)
  const statuses: number[] = []
  for (let i = 0; i < 32; i++) {
    statuses.push(
      (await call('POST', `/pdf-sync/${r.id}/log`, appendPayload(r, randomBytes(512 * 1024))))
        .status,
    )
  }
  check(
    '32 bodies of 512 KiB (16 MiB exactly) accepted',
    statuses.every(s => s === 200),
    statuses,
  )
  const over = await call('POST', `/pdf-sync/${r.id}/log`, appendPayload(r, randomBytes(1)))
  check('one more byte past 16 MiB -> 413', over.status === 413, over)
  const freed = await call(
    'POST',
    `/pdf-sync/${r.id}/compact`,
    compactPayload(r, 32, randomBytes(1024)),
  )
  check(
    'compaction of a full room is accepted',
    freed.status === 200 && freed.json.seq === 32,
    freed,
  )
  const after = await call(
    'POST',
    `/pdf-sync/${r.id}/log`,
    appendPayload(r, randomBytes(512 * 1024)),
  )
  check(
    'append after compaction fits again, seq 33',
    after.status === 200 && after.json.seq === 33,
    after,
  )
}

let child: ReturnType<typeof spawn> | null = null
const relayLog: string[] = []
try {
  if (!process.env.PDF_SYNC_RELAY) {
    log(`$ ${devCommand.join(' ')}`)
    child = spawn(devCommand[0], devCommand.slice(1), {
      cwd: path.resolve(import.meta.dir, '../../..'),
      env: { ...process.env, WRANGLER_SEND_METRICS: 'false' },
      detached: true,
    })
    child.stdout?.on('data', chunk => relayLog.push(String(chunk)))
    child.stderr?.on('data', chunk => relayLog.push(String(chunk)))
  }
  await waitForRelay()
  log(`relay ${relay} at ${new Date().toISOString()}`)
  await scenario()
  await limits()
} catch (error) {
  check('replay ran to the end', false, String(error))
} finally {
  if (child?.pid) process.kill(-child.pid, 'SIGINT')
  log(`${passed} passed, ${failed} failed`)
  writeFileSync(path.join(artifacts, 'replay.txt'), `${lines.join('\n')}\n`)
  if (relayLog.length) writeFileSync(path.join(artifacts, 'relay.log'), relayLog.join(''))
}
process.exit(failed === 0 ? 0 : 1)
