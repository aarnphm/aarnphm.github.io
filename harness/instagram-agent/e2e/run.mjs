// Runs the real Worker in workerd against a fake Instagram and a fake Gemini.
//   node harness/instagram-agent/e2e/run.mjs
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { chatTools } from './chat-tools.mjs'
import { fakeBrowserConfig, fakeGemini, fakeInstagram } from './fakes.mjs'
import { formulasAndMemory } from './formulas-memory.mjs'
import { liveConnection } from './live.mjs'
import { webAndMedia } from './web-media.mjs'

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
  DAILY_USD: '3',
  POLL_ACTIVE_MS: '150',
  POLL_IDLE_MS: '150',
}
const worker = spawn(
  join(root, 'node_modules/.bin/wrangler'),
  [
    'dev',
    ...fakeBrowserConfig(state, resolve(here, '..')).flatMap(path => ['-c', path]),
    '--local',
    '--port',
    String(port),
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
const admin = async (method, path, body) =>
  (
    await fetch(url(`/api${path}`), { method, body, headers: { authorization: 'Bearer admin' } })
  ).json()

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
  const from = instagram.polls
  await until(`${count} polls`, () => instagram.polls >= from + count)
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
  const old = Date.now() - 3_600_000
  for (let i = 0; i < 70; i++) {
    const timestamp_ms = String(old + i * 1000)
    instagram.add(i % 2 ? '1' : '2', `old message ${i}`, { timestamp_ms })
  }
  instagram.mention('1', 'question from before the bot started')
  await until(
    'the worker',
    () =>
      fetch(url('/api/status')).then(
        r => r.status === 404,
        () => false,
      ),
    30_000,
  )

  await check('status and log refuse callers without the admin token', async () => {
    for (const path of ['/api/status', '/api/log', '/api/users']) {
      const response = await fetch(url(path))
      assert.deepEqual([response.status, await response.text()], [404, 'not found'])
    }
    // The Worker would say "not found". The page comes from the static files, without it.
    for (const path of ['/', '/status', '/wp-login.php', '/404', '/a/b?c']) {
      const response = await fetch(url(path), { headers: { authorization: 'Bearer admin' } })
      assert.equal(response.status, 404, path)
      assert.match(await response.text(), /<h1>nothing here<\/h1>/, path)
    }
  })
  await fetch(url('/cdn-cgi/handler/scheduled?cron=*/5+*+*+*+*'))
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
      assert.match(
        call.system_instruction,
        /^You are @a\.box\.of\._[\s\S]*# Whose instructions count/,
      )
      const first = gemini.first()
      assert.match(first, /asker,Ana Lima\n[\s\S]*messages_after_asker_last_wrote,2/)
      assert.match(first, /name,username,in_chat,messages,last_wrote\n[\s\S]*\ncy,cy,yes,0,/)
      assert.match(first, /id,time,name,reply_to,text\n[\s\S]*,Bo Tran,,i can drive\n/)
      assert.match(first, /x@a\.box\.of\._mail/)
      assert.doesNotMatch(first, /old message 0\n/)
      assert.match(first, /Ana Lima to @a\.box\.of\._: catch me up$/)
      await polls(4)
      assert.equal(instagram.sends.length, 1)
    },
  )
  await check('replying to the bot counts as a mention', async () => {
    const own = instagram.messages.findLast(message => message.sender_fbid === '900')
    await reply(instagram.add('1', 'are you sure?', { replied_to_message_id: own.message_id }))
    assert.match(
      gemini.first(),
      /your_name,box\n[\s\S]*asker_replies_to,box\nmessage_replied_to,"Sunday 8am, bo/,
    )
  })
  await check('the log has its own answers, and a catch-up skips questions to it', async () => {
    const plain = instagram.add('2', 'heading out now')
    await polls(2)
    gemini.answer = 'Answer one.'
    const asked = instagram.mention('2', 'and now?')
    await reply(asked)
    await polls(2)
    instagram.add('1', 'lol same question', { replied_to_message_id: asked.message_id })
    await polls(2)
    await reply(instagram.mention('2', 'and the time?'))
    const input = gemini.first()
    const log = input.split('recent.csv')[1].split('\n\n')[0]
    const id = text => new RegExp(`^(\\d+),.*${text}`, 'm').exec(log)?.[1]
    const question = id('and now\\?')
    assert.match(log, new RegExp(`,box,${question},Answer one\\.$`, 'm'))
    assert.match(log, new RegExp(`,Ana Lima,${question},lol same question$`, 'm'))
    assert.ok(!log.includes('and the time'))
    // Questions to the bot do not count as having read the chat.
    const after = log.split(plain.text_body)[1].trim().split('\n').length
    assert.match(input, new RegExp(`messages_after_asker_last_wrote,${after}\n`))
  })
  await chatTools({ check, reply, polls, instagram, gemini, admin })
  await webAndMedia({ check, reply, until, polls, instagram, gemini, admin, url })
  await liveConnection({ check, reply, until, polls, instagram, gemini, admin })
  await formulasAndMemory({ check, reply, until, polls, instagram, gemini, admin })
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
    for (const row of ['Ana Lima,ana,yes', 'Bo Tran,bo,yes', 'cy,cy,yes'])
      assert.ok(gemini.first().includes(`\n${row},`))
  })
  await check('help? explains the bot in one message, without Gemini', async () => {
    const [calls, sends] = [gemini.calls.length, instagram.sends.length]
    const { text } = await reply(instagram.mention('5', 'Help?'))
    for (const command of ['help?', 'memory?', 'usage?', 'system: <text>', 'system?', 'reset']) {
      assert.ok(text.includes(command), command)
    }
    assert.match(text, /To follow up, mention me or reply to my message\.$/)
    await polls(2)
    assert.equal(instagram.sends.length, sends + 1)
    assert.equal(gemini.calls.length, calls)
    // A question that only starts with the word is still a question.
    gemini.answer = 'sure'
    assert.equal((await reply(instagram.mention('5', 'help me pick a movie'))).text, 'sure')
  })
  await check('the group can set, show and reset its prompt', async () => {
    await reply(instagram.mention('1', 'system: answer like a pirate'))
    await reply(instagram.mention('2', 'hello'))
    assert.match(
      gemini.calls.at(-1).system_instruction,
      /^You are @a\.box\.of\._[\s\S]*answer like a pirate$/,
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
      const cy = async (nickname, text) => {
        gemini.lookups = [[['save_nickname', { nickname }]]]
        await reply(instagram.mention('3', text))
        return gemini.results()[0]
      }
      gemini.answer = 'done'
      assert.equal(await cy('Captain 🏴‍☠️', 'call me Captain'), 'Saved. cy is now called "Captain".')
      assert.match(await cy('bo tran', 'call me Bo Tran'), /^Not saved/)
      assert.match(gemini.first(), /Captain to @a\.box\.of\._: call me Bo Tran$/)
      assert.equal(await cy('', 'use my real name'), 'Removed. Captain is now called "cy".')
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
    const log = (await admin('GET', '/log')).map(row => row.text)
    for (const i of [0, 27, 54]) assert.ok(log.includes(`burst ${i}`))
  })
  await check('unsent messages are deleted and edits replace the text', async () => {
    const gone = instagram.add('1', 'secret plan')
    const edited = instagram.add('1', 'dinner at 7')
    instagram.add('2', 'ok')
    await polls(3)
    instagram.messages.splice(instagram.messages.indexOf(gone), 1)
    instagram.edit(edited, 'dinner at 9')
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
  await check('an edit or unsend far up in a busy chat still changes the log', async () => {
    const edited = instagram.add('3', 'tent is with cy')
    const gone = instagram.add('3', 'never mind that')
    await polls(2)
    for (let i = 0; i < 60; i++) instagram.add('3', `chatter ${i}`)
    await polls(2)
    instagram.edit(edited, 'tent is with bo')
    instagram.messages.splice(instagram.messages.indexOf(gone), 1)
    const texts = async () => (await admin('GET', '/log?user=cy')).map(row => row.text)
    await until('the edit', async () => (await texts()).includes('tent is with bo'))
    const log = await texts()
    assert.ok(!log.includes('tent is with cy') && !log.includes('never mind that'))
    assert.equal(log.filter(text => text.startsWith('chatter')).length, 60)
  })
  await check(
    'an edited question is answered again, and an edited prompt replaces it',
    async () => {
      const answers = asked => instagram.sends.filter(send => send.replyTo === asked.message_id)
      gemini.answer = 'first'
      const asked = instagram.mention('4', 'when is badmintn')
      await reply(asked)
      assert.ok(!gemini.first().includes('request_was_edited'))
      instagram.edit(asked, '@a.box.of._  When is BADMINTN')
      await polls(3)
      assert.equal(answers(asked).length, 1)
      gemini.answer = 'second'
      instagram.edit(asked, '@a.box.of._ when is tennis')
      await until('a second answer', () => answers(asked).length === 2)
      assert.equal(answers(asked)[1].text, 'second')
      assert.match(gemini.first(), /request_was_edited,yes\n[\s\S]*: when is tennis$/)
      const plain = instagram.add('4', 'whats the plan')
      await polls(2)
      instagram.edit(plain, '@a.box.of._ whats the plan')
      await reply(plain)
      const prompt = instagram.mention('4', 'system: talk like a pirate')
      await reply(prompt)
      instagram.edit(prompt, '@a.box.of._ system: talk like a judge')
      await until('a new prompt', () => answers(prompt).length === 2)
      assert.equal((await admin('GET', '/status')).prompt.text, 'talk like a judge')
      await reply(instagram.mention('4', 'reset'))
    },
  )
  await check('a long answer is split under the Instagram limit', async () => {
    const from = instagram.sends.length
    gemini.answer = 'This sentence is filler. '.repeat(90)
    await reply(instagram.mention('3', 'long one'))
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
  await check('a question that breaks the bot is given up, and holds up nobody else', async () => {
    gemini.nonsense = [
      '<html>busy</html>',
      '{"steps": [',
      ...Array.from({ length: 20 }, () => 'null'),
    ]
    const from = gemini.calls.length
    const broken = instagram.mention('6', 'break please')
    await polls(2)
    const { text } = await reply(instagram.mention('5', 'usage?'), 4000)
    assert.match(text, /^Today: /)
    assert.ok(!instagram.sends.some(send => send.replyTo === broken.message_id))
    assert.match((await reply(broken, 20_000)).text, /^I couldn't finish that one/)
    assert.equal(gemini.calls.length - from, 7)
    gemini.nonsense = []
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
    await fetch(url('/cdn-cgi/handler/scheduled?cron=*/5+*+*+*+*'))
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
