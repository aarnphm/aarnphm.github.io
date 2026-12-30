import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, statSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { promisify } from 'node:util'

/** Checks of `insta-agent poll`, which runs as it does in a terminal. */
export async function events({ check, reply, polls, url, instagram, gemini }) {
  const folder = mkdtempSync(join(tmpdir(), 'instagram-events-'))
  const file = join(folder, 'new/events.jsonl')
  const poll = async (token = 'admin') => {
    const script = join(import.meta.dirname, '../poll.py')
    const env = { ...process.env, INSTAGRAM_AGENT_URL: url('/api'), INSTAGRAM_AGENT_TOKEN: token }
    return (await promisify(execFile)('python3', [script, '--once', '--file', file], { env }))
      .stdout
  }
  const saved = () =>
    readFileSync(file, 'utf8')
      .trim()
      .split('\n')
      .map(line => JSON.parse(line))

  await check('poll shows each step of an answer, and continues where it stopped', async () => {
    await poll()
    const before = saved().length
    // Only this user may read the chat text in it.
    assert.equal(statSync(file).mode & 0o077, 0)
    gemini.answer = 'step by step'
    gemini.lookups = [[['search_chat', { terms: ['dinner'] }]]]
    const asked = instagram.mention('5', 'when is dinner?')
    await reply(asked)
    await polls(2)
    const shown = await poll()
    const all = saved()
    const kinds = all.slice(before).map(event => event.problem ?? event.kind)
    assert.deepEqual(
      // The fake Instagram has its live connection off here, so there are no typing dots.
      kinds.filter(kind => kind !== 'live' && !kind.startsWith('no typing dots: ')),
      ['message', 'thinking', 'step', 'tool', 'step', 'answer', 'message'],
    )
    assert.equal(new Set(all.map(event => event.id)).size, all.length)
    const answer = all.findLast(event => event.kind === 'answer')
    assert.ok(answer.text.includes('when is dinner?'))
    assert.ok(answer.turns === 2 && answer.total >= answer.ms && answer.usd > 0)
    assert.match(shown, /  tool      search_chat \d+\.\ds \{"terms": \["dinner"\]\}\n/)
    assert.match(shown, /  message   Bob: step by step /)
    assert.equal(await poll(), '')
    assert.equal(saved().length, all.length)
  })
  await check('poll stops when the token is refused', async () => {
    await assert.rejects(poll('wrong'), /Could not read events: HTTP Error 404/)
  })
  rmSync(folder, { recursive: true })
}
