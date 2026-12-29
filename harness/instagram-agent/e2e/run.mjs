// Runs the real Worker in workerd against a fake Instagram and a fake Gemini.
//   node harness/instagram-agent/e2e/run.mjs
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { fakeGemini, fakeInstagram } from './fakes.mjs'

const here = import.meta.dirname
const root = resolve(here, '../../..')
const artifacts = join(root, 'docs/verification/instagram-agent/artifacts')
const instagram = await fakeInstagram()
const gemini = await fakeGemini()
const state = mkdtempSync(join(tmpdir(), 'instagram-agent-'))
const port = await new Promise(done => {
  const probe = createServer().listen(0, '127.0.0.1', () => {
    const { port } = probe.address()
    probe.close(() => done(port))
  })
})
const vars = {
  INSTAGRAM_ORIGIN: instagram.origin,
  GEMINI_ORIGIN: gemini.origin,
  GEMINI_API_KEY: 'fake',
  INSTAGRAM_COOKIES: 'sessionid=s1; csrftoken=old; ds_user_id=90; other=dropped',
  INSTAGRAM_THREAD_ID: '777',
  ADMIN_TOKEN: 'admin',
  POLL_ACTIVE_MS: '150',
  POLL_IDLE_MS: '150',
}
const worker = spawn(
  join(root, 'node_modules/.bin/wrangler'),
  [
    'dev',
    '-c',
    join(here, '../wrangler.toml'),
    '--local',
    '--port',
    String(port),
    '--test-scheduled',
    '--persist-to',
    state,
    '--show-interactive-dev-session=false',
    ...Object.entries(vars).flatMap(([key, value]) => ['--var', `${key}:${value}`]),
  ],
  { cwd: root, env: { ...process.env, CI: '1' }, detached: true },
)
let output = ''
for (const stream of [worker.stdout, worker.stderr]) stream.on('data', chunk => (output += chunk))
const url = path => `http://127.0.0.1:${port}${path}`
const admin = async (method, path) =>
  (await fetch(url(path), { method, headers: { authorization: 'Bearer admin' } })).json()

const sleep = ms => new Promise(done => setTimeout(done, ms))
async function until(what, test, limit = 8000) {
  const deadline = Date.now() + limit
  while (Date.now() < deadline) {
    const value = await test()
    if (value) return value
    await sleep(50)
  }
  throw new Error(`timed out waiting for ${what}`)
}
const reply = (trigger, limit) =>
  until(
    `a reply to ${trigger.text_body}`,
    () => instagram.sends.find(s => s.replyTo === trigger.message_id),
    limit,
  )
const polls = async count => {
  const from = instagram.requests
  await until(`${count} polls`, () => instagram.requests >= from + count)
}

const results = []
async function check(name, run) {
  const started = Date.now()
  try {
    await run()
    results.push({ name, ok: true, ms: Date.now() - started })
  } catch (error) {
    results.push({ name, ok: false, ms: Date.now() - started, error: error.message })
  }
  const last = results.at(-1)
  console.log(
    `${last.ok ? 'ok  ' : 'FAIL'} ${name} (${last.ms} ms)${last.ok ? '' : `\n     ${last.error}`}`,
  )
}

try {
  for (let i = 0; i < 70; i++) instagram.add(i % 2 ? '1' : '2', `old message ${i}`)
  instagram.mention('1', 'question from before the bot started')
  await until(
    'the worker',
    () =>
      fetch(url('/status')).then(
        r => r.status === 404,
        () => false,
      ),
    30_000,
  )

  await check('status and log refuse callers without the admin token', async () => {
    for (const path of ['/status', '/log', '/users'])
      assert.equal((await fetch(url(path))).status, 404)
  })
  await fetch(url('/__scheduled?cron=*/5+*+*+*+*'))
  await check('first start saves the whole history and answers nothing old', async () => {
    await until('backfill', async () => (await admin('GET', '/status')).backfill === 'done')
    assert.equal((await admin('GET', '/status')).messages, 71)
    assert.equal(instagram.sends.length, 0)
  })
  await check('messages that do not mention the bot get no reply', async () => {
    instagram.add('1', 'ridge trail sunday 8am')
    instagram.add('2', 'i can drive')
    instagram.add('2', 'email me at x@a.box.of._mail')
    await polls(4)
    assert.equal(gemini.calls.length, 0)
  })
  await check(
    'a mention gets one threaded reply, built from the log and the base prompt',
    async () => {
      gemini.answer = '**Sunday 8am**, bo drives. @a.box.of._'
      const sent = await reply(instagram.mention('1', 'catch me up'))
      assert.equal(sent.text, 'Sunday 8am, bo drives. @a.box.of._')
      const call = gemini.calls.at(-1)
      assert.equal(call.model, 'gemini-helium')
      assert.equal(call.generation_config.thinking_level, 'medium')
      assert.match(call.system_instruction, /member of a private Instagram group chat/)
      assert.match(call.input, /Bo Tran: i can drive/)
      assert.match(call.input, /old message 0/)
      assert.match(call.input, /x@a\.box\.of\._mail/)
      assert.match(call.input, /Ana Lima to @a\.box\.of\._: catch me up$/)
      await polls(4)
      assert.equal(instagram.sends.length, 1)
    },
  )
  await check('the next prompt starts with the previous log, so Gemini can cache it', async () => {
    const before = gemini.calls.at(-1).input.split('\n\n')[0]
    await reply(instagram.mention('2', 'and now?'))
    assert.ok(gemini.calls.at(-1).input.startsWith(before))
  })
  await check('replying to the bot counts as a mention', async () => {
    const own = instagram.messages.findLast(message => message.sender_fbid === '900')
    await reply(instagram.add('1', 'are you sure?', { replied_to_message_id: own.message_id }))
    assert.match(
      gemini.calls.at(-1).input,
      /You are box \(@a\.box\.of\._\)[\s\S]*Ana Lima is replying to box's message/,
    )
  })
  await check('the log leaves out messages to the bot and its answers', async () => {
    const asked = instagram.messages.findLast(message => message.text_body?.includes('and now?'))
    instagram.add('2', 'lol same question', { replied_to_message_id: asked.message_id })
    await reply(instagram.mention('1', 'and the time?'))
    const [log, facts] = gemini.calls.at(-1).input.split('\n\n')
    assert.match(log, /Bo Tran: lol same question/)
    assert.doesNotMatch(log, /catch me up|and now\?|are you sure|bo drives|and the time/)
    assert.match(facts, /Ana Lima to @a\.box\.of\._: and the time\?$/)
  })
  await check('@username in a reply becomes a tag, only for people in the chat', async () => {
    gemini.answer = '😀 @bo. ask @nobody or mail x@ana.com, then @Ana and @bo'
    const { text, mentions, mentionedIds } = await reply(instagram.mention('1', 'tag them'))
    assert.deepEqual(
      mentions.map(tag => [text.slice(tag.offset, tag.offset + tag.length), tag.fbid]),
      [
        ['@bo', '2'],
        ['@Ana', '1'],
        ['@bo', '2'],
      ],
    )
    assert.deepEqual(mentionedIds, ['2', '1'])
    gemini.answer = 'no tags here'
    assert.equal((await reply(instagram.mention('1', 'plain'))).mentions, null)
    assert.match(
      gemini.calls.at(-1).input,
      /Others in the chat: Ana Lima \(@ana\), Bo Tran \(@bo\), cy \(@cy\)\./,
    )
  })
  await check('the group can set, show and reset its prompt', async () => {
    await reply(instagram.mention('1', 'system: answer like a pirate'))
    await reply(instagram.mention('2', 'hello'))
    assert.match(
      gemini.calls.at(-1).system_instruction,
      /member of a private[\s\S]*answer like a pirate$/,
    )
    const shown = await reply(instagram.mention('2', 'system?'))
    assert.match(shown.text, /Set by Ana Lima at .*\nanswer like a pirate/)
    await reply(instagram.mention('2', 'reset'))
    await reply(instagram.mention('1', 'hello again'))
    assert.doesNotMatch(gemini.calls.at(-1).system_instruction, /pirate/)
  })
  await check(
    'people can save, keep and drop their own nickname, but not take a name in use',
    async () => {
      const input = () => gemini.calls.at(-1).input
      gemini.answer = 'done'
      gemini.nextNickname = 'Captain 🏴‍☠️'
      await reply(instagram.mention('3', 'call me Captain. when is the hike?'))
      assert.match(
        input(),
        /saved the nickname "Captain" for cy[\s\S]*Captain to @a\.box\.of\._: call me Captain/,
      )
      assert.equal(gemini.calls.at(-1).tools, undefined)
      gemini.nextNickname = 'bo tran'
      await reply(instagram.mention('3', 'call me Bo Tran'))
      assert.match(input(), /Not saved[\s\S]*Captain to @/)
      gemini.nextNickname = ''
      await reply(instagram.mention('3', 'use my real name'))
      assert.match(input(), /removed Captain's nickname[\s\S]*cy to @/)
    },
  )
  await check('an overloaded Gemini is retried on the same model', async () => {
    gemini.failures = 2
    const from = gemini.calls.length
    await reply(instagram.mention('2', 'still there?'))
    assert.deepEqual(
      gemini.calls.slice(from).map(call => call.model),
      Array(3).fill('gemini-helium'),
    )
  })
  await check('a send whose response is lost is not repeated', async () => {
    instagram.loseNextResponse = true
    gemini.answer = 'only once'
    await reply(instagram.mention('1', 'say it once'))
    await until('the queue to empty', async () => (await admin('GET', '/status')).waiting === 0)
    assert.equal(instagram.sends.filter(sent => sent.text === 'only once').length, 1)
  })
  await check('expired page tokens are reloaded', async () => {
    instagram.token = 'dtsg-2'
    gemini.answer = 'fresh'
    await reply(instagram.mention('2', 'after token change'))
  })
  await check('a burst longer than one page leaves no gap', async () => {
    for (let i = 0; i < 55; i++) instagram.add('2', `burst ${i}`)
    await reply(instagram.mention('2', 'what was that'))
    for (const i of [0, 27, 54])
      assert.match(gemini.calls.at(-1).input, new RegExp(`burst ${i}\\n`))
  })
  await check('unsent messages are deleted and edits replace the text', async () => {
    const gone = instagram.add('1', 'secret plan')
    const edited = instagram.add('1', 'dinner at 7')
    instagram.add('2', 'ok')
    await polls(3)
    instagram.messages.splice(instagram.messages.indexOf(gone), 1)
    edited.text_body = edited.content.text_body = 'dinner at 9'
    await polls(3)
    instagram.add('1', 'sent by mistake')
    await polls(3)
    instagram.messages.pop()
    await polls(3)
    const log = (await admin('GET', '/log?user=ana')).map(row => row.text)
    assert.ok(
      !log.includes('secret plan') &&
        !log.includes('sent by mistake') &&
        !log.includes('dinner at 7') &&
        log.includes('dinner at 9'),
    )
  })
  await check('a long answer is split under the Instagram limit', async () => {
    const from = instagram.sends.length
    gemini.answer = 'This sentence is filler. '.repeat(90)
    await reply(instagram.mention('2', 'long one'))
    const parts = await until(
      '3 parts',
      () => instagram.sends.length >= from + 3 && instagram.sends.slice(from),
    )
    assert.ok(parts.every(part => part.text.length <= 1000))
    assert.equal(parts.filter(part => part.replyTo).length, 1)
  })
  await check('one person cannot flood it', async () => {
    gemini.answer = 'ok'
    const from = gemini.calls.length
    for (let i = 0; i < 15; i++) instagram.mention('2', `spam ${i}`)
    await until('the queue to empty', async () => {
      await polls(2)
      return (await admin('GET', '/status')).waiting === 0
    })
    assert.ok(gemini.calls.length - from <= 8, `${gemini.calls.length - from} calls`)
  })
  await check('the daily budget stops Gemini calls', async () => {
    gemini.usage = { total_input_tokens: 3_000_000, total_output_tokens: 0 }
    await reply(instagram.mention('3', 'expensive'))
    const from = gemini.calls.length
    assert.match((await reply(instagram.mention('3', 'one more'))).text, /budget/)
    assert.equal(gemini.calls.length, from)
  })
  await check('a checkpoint halts it, and cron does not restart it', async () => {
    instagram.checkpoint = true
    await until('halt', async () => (await admin('GET', '/status')).mode === 'halted')
    const from = instagram.requests
    await fetch(url('/__scheduled?cron=*/5+*+*+*+*'))
    await sleep(800)
    assert.equal(instagram.requests, from)
    assert.match((await admin('GET', '/status')).reason, /challenge/)
  })
  await check('every request carried the session cookie and the current csrf token', () => {
    assert.deepEqual(instagram.rejected, [])
  })
} finally {
  process.kill(-worker.pid, 'SIGTERM')
  instagram.close()
  gemini.close()
  await sleep(300)
  rmSync(state, { recursive: true, force: true })
  mkdirSync(artifacts, { recursive: true })
  writeFileSync(join(artifacts, 'worker.log'), output)
  writeFileSync(
    join(artifacts, 'results.json'),
    JSON.stringify(
      {
        command: 'node harness/instagram-agent/e2e/run.mjs',
        at: new Date().toISOString(),
        results,
        sends: instagram.sends,
      },
      null,
      2,
    ),
  )
}
const failed = results.filter(result => !result.ok).length
console.log(`${results.length - failed}/${results.length} passed`)
process.exit(failed || results.length === 0 ? 1 : 0)
