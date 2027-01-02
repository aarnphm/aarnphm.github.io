import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const DAY = 86_400_000
// Instagram exports write each UTF-8 byte as its own character.
const mangle = text => Buffer.from(text, 'utf8').toString('latin1')

/** An export with two pages, a reaction, a share, someone who left, and one message already saved. */
function convertExport(saved) {
  const folder = mkdtempSync(join(tmpdir(), 'instagram-export-'))
  const long = Array.from({ length: 1200 }, (_, i) => ({
    sender_name: 'Bo Tran',
    timestamp_ms: saved - 20 * DAY + i * 1000,
    content: `filler ${i}`,
  }))
  const pages = [
    [
      { sender_name: 'Bo Tran', timestamp_ms: saved + 1, content: 'already saved' },
      {
        sender_name: 'Dee Okafor',
        timestamp_ms: saved - DAY,
        content: mangle('café at 7, "bring cash"\nok?'),
      },
      {
        sender_name: 'Bo Tran',
        timestamp_ms: saved - DAY + 1,
        content: mangle('Reacted ❤️ to your message '),
      },
      {
        sender_name: mangle('⋆⁺₊✶ 𝔸𝕟𝕒 Lima'),
        timestamp_ms: saved - DAY + 2,
        content: 'Ana sent an attachment.',
        share: { link: 'https://example.com/a', share_text: 'a reel' },
      },
      { sender_name: 'Bo Tran', timestamp_ms: saved - DAY + 3, photos: [{ uri: 'x.jpg' }] },
    ],
    long,
  ]
  pages.forEach((messages, i) =>
    writeFileSync(join(folder, `message_${i + 1}.json`), JSON.stringify({ messages })),
  )
  const script = join(import.meta.dirname, '../import-history.py')
  const batches = execFileSync('python3', [script, folder], {
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'ignore'],
  })
  rmSync(folder, { recursive: true })
  return batches.trim().split('\n')
}

/**
 * Checks of what the model can look up. Most are dry runs, which have no limit per person.
 * The fake model makes the calls it is told to make.
 */
export async function chatTools({ check, reply, polls, instagram, gemini, admin }) {
  const lookUp = async (...calls) => {
    gemini.lookups = [calls]
    await admin('POST', '/ask', JSON.stringify({ username: 'gia', request: 'look it up' }))
    return gemini.results()
  }

  await check('an export adds older history once, matched to the right people', async () => {
    const oldest = (await admin('GET', '/status')).stored.oldestMessage
    const batches = convertExport(oldest)
    assert.equal(batches.length, 2)
    const load = async () => {
      let added = 0
      for (const batch of batches) added += (await admin('POST', '/import', batch)).added
      return added
    }
    assert.equal(await load(), 1203)
    assert.equal(await load(), 0)
    const [cash, reel] = await lookUp(
      ['query_chat', { sql: "SELECT name, text FROM chat WHERE text LIKE '%BRING cash%'" }],
      ['query_chat', { sql: "SELECT name, text FROM chat WHERE name = 'Ana Lima' LIMIT 1" }],
    )
    assert.equal(cash, '1 rows\nname,text\nDee Okafor,"café at 7, ""bring cash"" / ok?"')
    assert.equal(reel, '1 rows\nname,text\nAna Lima,[shared] a reel | https://example.com/a')
    assert.match(gemini.first(), /Dee Okafor,Dee Okafor,no,1,/)
  })

  await check('each turn resends the earlier steps unchanged, and answers every call', async () => {
    gemini.lookups = [
      [
        ['query_chat', { sql: "SELECT * FROM chat WHERE text LIKE '%ridge%'" }],
        ['query_chat', { sql: 'SELECT COUNT(*) FROM chat' }],
      ],
      [['query_chat', { sql: 'SELECT * FROM chat ORDER BY ts DESC LIMIT 5' }]],
    ]
    const from = gemini.calls.length
    await reply(instagram.mention('5', 'where is the hike?'))
    const [one, two, three] = gemini.calls.slice(from).map(call => call.input)
    assert.equal(gemini.calls.length, from + 3)
    assert.deepEqual(two.slice(0, one.length), one)
    assert.deepEqual(three.slice(0, two.length), two)
    // Whatever came before the question stays in front of it.
    const added = two.slice(one.length)
    assert.deepEqual(
      added.map(step => step.type),
      ['thought', 'function_call', 'function_call', 'function_result', 'function_result'],
    )
    assert.match(added[0].signature, /^signed-/)
    assert.deepEqual([added[3].call_id, added[4].call_id], [added[1].id, added[2].id])
    const { turns, lookups } = (await admin('GET', '/status')).lastAnswer
    assert.deepEqual([turns, lookups.length], [3, 3])
  })

  await check(
    'search finds words by similar spelling, newest first, with what is around them',
    async () => {
      for (const text of [
        'go to Ridgeway',
        'rigdeway??',
        'the RIDGWAY one',
        'bridge',
        'R\u00e9sum\u00e9',
      ]) {
        instagram.add('2', text)
      }
      await polls(2)
      const [ridge, short, resume, none] = await lookUp(
        ['search_chat', { terms: ['ridgeway'], context: 0 }],
        ['search_chat', { terms: ['filler 1', 'nope'], limit: 5, context: 1 }],
        ['search_chat', { terms: ['RESUME'] }],
        ['search_chat', { terms: [' '] }],
      )
      assert.match(ridge, /^3 messages\. ridgeway: 3 \(with rigdeway, ridgway\)\.\nid,time,/)
      assert.match(short, /^311 messages\. filler 1: 311; nope: 0\. Only the newest 5 are shown\./)
      assert.equal(short.split('\n').length, 9)
      assert.match(resume, /R\u00e9sum\u00e9/)
      assert.match(none, /^Error: terms is empty/)
      const id = Number(/\n(\d+),[^\n]*rigdeway/.exec(ridge)[1])
      const near = d => `(SELECT n ${d} FROM chat WHERE id = ${id})`
      const sql = `SELECT text FROM chat WHERE n BETWEEN ${near('- 1')} AND ${near('+ 1')} ORDER BY n`
      const [around] = await lookUp(['query_chat', { sql }])
      assert.equal(around, '3 rows\ntext\ngo to Ridgeway\nrigdeway??\nthe RIDGWAY one')
    },
  )

  await check('a query reads the chat, and can neither change it nor reach the login', async () => {
    const ask = async (...queries) => lookUp(...queries.map(sql => ['query_chat', { sql }]))
    const [count, hours, replies] = await ask(
      "SELECT name, COUNT(*) AS n FROM chat WHERE text LIKE '%filler%' GROUP BY name",
      'SELECT substr(time, 12, 2) AS hour, COUNT(*) FROM chat GROUP BY hour',
      'SELECT a.name, b.name AS answers FROM chat a JOIN chat b ON b.id = a.reply_to LIMIT 3',
    )
    assert.equal(count, '1 rows\nname,n\nBo Tran,1200')
    assert.match(hours, /^\d+ rows\nhour,COUNT\(\*\)\n\d\d,\d+/)
    assert.match(replies, /^3 rows\nname,answers\nBob,/)
    const [all, wrong, gone, dropped, view, secret, meta] = await ask(
      'SELECT id, text FROM chat',
      'SELECT nope FROM chat',
      'DELETE FROM messages',
      'DROP TABLE messages; SELECT 1',
      "CREATE TABLE extra (a); SELECT 'made' AS a",
      'SELECT * FROM _cf_KV',
      'SELECT group_concat(key || value) AS a FROM meta',
    )
    assert.match(all, /^400 rows[\s\S]*Only the first 400 rows are shown\. Go on/)
    assert.match(wrong, /^Error: .*no such column: nope/)
    for (const result of [gone, dropped, view]) assert.match(result, /^\d rows|^Error/)
    assert.match(secret, /^Error: .*(prohibited|not authorized)/)
    assert.ok(!/s1|sessionid|csrftoken/.test(meta), meta)
    assert.match(
      (await lookUp(['delete_chat', {}]))[0],
      /^Error: there is no tool called delete_chat/,
    )
    const [own] = await ask(
      "SELECT name FROM chat WHERE text LIKE 'Sunday 8am, bo drives%' LIMIT 1",
    )
    assert.equal(own, '1 rows\nname\nBob')
    const [after, tables] = await ask(
      'SELECT COUNT(*) > 1200 AS kept FROM chat',
      "SELECT name FROM sqlite_master WHERE name IN ('chat', 'extra') AND type = 'table'",
    )
    assert.equal(after, '1 rows\nkept\n1')
    assert.equal(tables, '0 rows\nname')
  })

  await check('a model that never stops looking is made to answer', async () => {
    gemini.lookups = Array.from({ length: 30 }, () => [['query_chat', { sql: 'SELECT 1' }]]).slice(
      0,
      9,
    )
    const from = gemini.calls.length
    await reply(instagram.mention('5', 'loop'))
    const calls = gemini.calls.slice(from)
    assert.equal(calls.length, 10)
    assert.deepEqual(
      calls.map(call => call.generation_config.tool_choice),
      [...Array(9).fill('auto'), 'none'],
    )
  })

  await check('a dry run answers without posting, and cannot change names', async () => {
    const sent = instagram.sends.length
    gemini.answer = 'dry \u2014 5\u20136 people'
    const result = await admin(
      'POST',
      '/ask',
      JSON.stringify({ username: 'bo', request: 'who is in?' }),
    )
    assert.deepEqual(result.parts, ['dry, 5 to 6 people'])
    assert.match(gemini.first(), /Bo Tran to @a\.box\.of\._: who is in\?$/)
    assert.ok(!JSON.stringify(gemini.calls.at(-1).tools).includes('save_nickname'))
    assert.equal(instagram.sends.length, sent)
  })
}
