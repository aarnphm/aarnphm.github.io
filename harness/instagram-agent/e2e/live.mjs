import assert from 'node:assert/strict'
import { realpathSync } from 'node:fs'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'

const wrangler = realpathSync(resolve(import.meta.dirname, '../../../node_modules/wrangler'))
const miniflare = createRequire(`${wrangler}/package.json`).resolve('miniflare')
const { WebSocketServer } = createRequire(miniflare)('ws')

const header = (type, body) => Buffer.from([type, 0, 0, body.length & 255, body.length >> 8, 0])
const frame = (type, body) => Buffer.concat([header(type, body), body])
const field = (id, body) => {
  const size = body.length < 128 ? [body.length] : [(body.length & 127) | 128, body.length >> 7]
  return Buffer.concat([Buffer.from([(id << 3) | 2, ...size]), body])
}

/** Instagram's two live sockets. They refuse everyone until `on` is set. */
export function fakeLive(server, chat) {
  const live = { on: false, open: new Set(), started: [], typing: [], acks: 0, pings: 0 }
  const sockets = new WebSocketServer({ noServer: true })
  const operation = (socket, id, body) => {
    const payload = field(2, field(id, Buffer.from(body))).toString('base64')
    const json = Buffer.from(JSON.stringify({ request_id: null, payload }))
    socket.send(frame(13, Buffer.concat([Buffer.from([1, 128]), json])))
  }
  /** Announces a change the way Instagram does. */
  live.tell = type => {
    const delta = { __typename: type, uq_seq_id: String(++live.position), thread_fbid: '777' }
    const body = JSON.stringify([{ data: { slide_delta_processor: [delta] } }])
    for (const socket of live.open) operation(socket, 3, `\x08\x01\x12${body}`)
  }
  live.position = 41
  live.resnapshot = () => {
    for (const socket of live.open) operation(socket, 2, 'too old')
  }
  server.on('upgrade', (request, socket, head) => {
    const path = request.url.split('?')[0]
    if (!request.headers.cookie?.includes('sessionid=s1'))
      chat.rejected.push('a socket had no cookie')
    if (!live.on) return socket.end('HTTP/1.1 503 Unavailable\r\ncontent-length: 0\r\n\r\n')
    sockets.handleUpgrade(request, socket, head, client => {
      client.on('close', () => live.open.delete(client))
      client.on('message', bytes => {
        if (bytes[0] === 9) {
          live.pings++
          return client.send(Buffer.from([10]))
        }
        if (bytes[0] === 12) return live.acks++
        const opening = bytes[0] === 15
        const data = opening ? bytes.subarray(6) : bytes
        assert.equal(data[0], 13)
        assert.equal(data.readUIntLE(3, 3), data.length - 6)
        const body = data.subarray(8).toString()
        if (opening) {
          client.send(
            Buffer.concat([frame(15, Buffer.from('{"code":200}')), frame(12, Buffer.from([0, 0]))]),
          )
          live.started.push({ path, query: new URLSearchParams(request.url.split('?')[1]), body })
          if (path === '/ws/lightspeed') {
            live.open.add(client)
            operation(client, 1, '\x08\x01')
          }
        } else {
          const sent = JSON.parse(/\{.*\}/.exec(body)[0])
          assert.match(body, /\/ig_send_message/)
          live.typing.push([sent.thread_id, sent.activity_status])
        }
      })
    })
  })
  return live
}

export async function liveConnection({ check, reply, until, polls, instagram, gemini, admin }) {
  const { live } = instagram
  const state = async () => (await admin('GET', '/status')).live

  await check('without the live connection it says why, and polling goes on', async () => {
    assert.match(await state(), /lightspeed: HTTP 503/)
    await polls(2)
  })

  await check('a new message is read as soon as Instagram announces it', async () => {
    live.on = true
    await admin('POST', '/resume')
    await until('a connection', async () => (await state()) === 'connected', 60_000)
    const [start] = live.started
    assert.equal(start.query.get('x-dgw-uuid'), '900')
    const request = JSON.parse(start.body)
    assert.equal(request.device_id, 'device-1')
    assert.deepEqual(JSON.parse(JSON.parse(request.payload).last_applied_cursor), { seq_id: 41 })
    // The backup poll runs every 600 ms, so five quick reads in a row are not luck.
    await polls(1)
    for (let i = 0; i < 5; i++) {
      const from = instagram.polls
      instagram.add('3', `live ${i}`)
      live.tell('SlideUQPPNewMessage')
      await until('a read', () => instagram.polls > from, 250)
    }
    const from = instagram.polls
    live.tell('SlideUQPPReadReceipt')
    await new Promise(done => setTimeout(done, 150))
    assert.ok(instagram.polls <= from + 1)
    await until('acks', () => live.acks >= 7)
  })

  await check('the typing dots show while it works on an answer, and then stop', async () => {
    live.typing.length = 0
    gemini.delay = 400
    const asked = instagram.mention('3', 'think hard')
    live.tell('SlideUQPPNewMessage')
    await until('dots', () => live.typing.length === 1)
    assert.ok(!instagram.sends.some(send => send.replyTo === asked.message_id))
    await reply(asked)
    gemini.delay = 0
    await until('no dots', () => live.typing.length === 2)
    assert.deepEqual(live.typing, [
      ['short-777', 1],
      ['short-777', 0],
    ])
  })

  await check('it starts over when Instagram says that it is too far behind', async () => {
    const before = live.started.filter(({ path }) => path === '/ws/lightspeed').length
    live.position = 90
    live.resnapshot()
    const starts = () => live.started.filter(({ path }) => path === '/ws/lightspeed')
    await until('a new start', () => starts().length > before, 20_000)
    assert.match(starts().at(-1).body, /seq_id\\*":90/)
    await until('a connection', async () => (await state()) === 'connected')
    live.on = false
    for (const socket of live.open) socket.close()
    await until('polling', async () => (await state()) !== 'connected')
  })
}
