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
 * Checks of what the model can look up. They ask as Eve and Finn, to stay under the limit per person.
 * The fake model makes the calls it is told to make.
 */
export async function chatTools({ check, reply, instagram, gemini, admin }) {
  const lookUp = async (...calls) => {
    gemini.lookups = [calls]
    await reply(instagram.mention('4', 'look it up'))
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
      ['search_chat', { terms: ['CAFÉ'], context: 0 }],
      ['search_chat', { terms: ['reel'], context: 1 }],
    )
    assert.match(
      cash,
      /^1 messages match[^\n]*\nid,time,name,reply_to,text\n\d+,[^,]+,Dee Okafor,,"café at 7, ""bring cash"" \/ ok\?"$/,
    )
    assert.match(
      reel,
      /Dee Okafor[^\n]*\n\d+,[^,]+,Ana Lima,,\[shared\] a reel \| https:\/\/example\.com\/a\n\d+,[^,]+,Bo Tran,,\[photo\]$/,
    )
    assert.match(gemini.first(), /Dee Okafor,Dee Okafor,no,1,/)
  })

  await check('each turn resends the earlier steps unchanged, and answers every call', async () => {
    gemini.lookups = [
      [
        ['search_chat', { terms: ['ridge'] }],
        ['count_messages', { by: 'person' }],
      ],
      [['read_chat', {}]],
    ]
    const from = gemini.calls.length
    await reply(instagram.mention('5', 'where is the hike?'))
    const [one, two, three] = gemini.calls.slice(from).map(call => call.input)
    assert.equal(gemini.calls.length, from + 3)
    assert.deepEqual(two.slice(0, one.length), one)
    assert.deepEqual(three.slice(0, two.length), two)
    assert.deepEqual(
      two.map(step => step.type),
      [
        'user_input',
        'thought',
        'function_call',
        'function_call',
        'function_result',
        'function_result',
      ],
    )
    assert.match(two[1].signature, /^signed-/)
    assert.deepEqual([two[4].call_id, two[5].call_id], [two[2].id, two[3].id])
    const { turns, lookups } = (await admin('GET', '/status')).lastAnswer
    assert.deepEqual([turns, lookups.length], [3, 3])
  })

  await check('search, read and count page through the log, with the bot in it', async () => {
    const [found, count, own] = await lookUp(
      ['search_chat', { terms: ['filler 1', 'nope'], person: '@BO', limit: 5, context: 0 }],
      ['count_messages', { by: 'person', terms: ['filler'] }],
      ['search_chat', { terms: ['look it up', 'catch me up'] }],
    )
    // 1, 10 to 19, 100 to 199 and 1000 to 1199.
    assert.match(found, /^311 messages match \(filler 1: 311; nope: 0\)\. Showing the newest 5\./)
    assert.equal(found.split('\n').length, 7)
    assert.match(count, /person,messages\nBo Tran,1200$/)
    assert.match(own, /^2 messages match[\s\S]*,box,\d+,"Sunday 8am, bo drives/)
    const id = Number(/\n(\d+),[^\n]*filler 1195\n/.exec(found)[1])
    const [around, forward] = await lookUp(
      ['read_chat', { around_id: id, limit: 5 }],
      ['read_chat', { from_id: id, limit: 2 }],
    )
    assert.deepEqual(
      [...around.matchAll(/filler (\d+)/g)].map(match => match[1]),
      ['1193', '1194', '1195', '1196', '1197'],
    )
    const next = Number(/Continue with from_id (\d+)/.exec(forward)[1])
    assert.match((await lookUp(['read_chat', { from_id: next, limit: 1 }]))[0], /filler 1197$/)
  })

  await check('a bad lookup is explained to the model', async () => {
    const errors = await lookUp(
      ['read_chat', { after: 'yesterday' }],
      ['search_chat', { terms: ['x'], person: 'zed' }],
      ['read_chat', { around_id: 999999 }],
      ['delete_chat', {}],
    )
    assert.match(errors[0], /^Error: "yesterday" is not YYYY-MM-DD/)
    assert.match(errors[1], /^Error: nobody is called "zed"\. People: .*Bo Tran/)
    assert.match(errors[2], /^Error: no message has id 999999/)
    assert.match(errors[3], /^Error: there is no tool called delete_chat/)
  })

  await check('a model that never stops looking is made to answer', async () => {
    gemini.lookups = Array.from({ length: 30 }, () => [['read_chat', { limit: 1 }]]).slice(0, 9)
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
