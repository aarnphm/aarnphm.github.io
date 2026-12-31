// Run from the repository root with pnpm exec tsx. Uses synthetic chat only.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtemp, mkdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { buildInput } from '../src/answer/message.ts'
import { systemPrompt } from '../src/answer/prompt.ts'
import { ChatLog } from '../src/chat/log.ts'

const revision = '2ebe9ef7ff309965a0669d6cf73f6f8b83b4df8d'
const temp = await mkdtemp(join(tmpdir(), 'ig-prefix-'))
const src = 'harness/instagram-agent/src'
const artifact = 'docs/verification/instagram-agent/artifacts/prefix-eval.json'
const shared = (a, b) => {
  const left = Buffer.from(a)
  const right = Buffer.from(b)
  let i = 0
  while (i < left.length && left[i] === right[i]) i++
  return i
}

try {
  execFileSync('tar', ['-x', '-C', temp], {
    input: execFileSync('git', ['archive', revision, src]),
  })
  await writeFile(join(temp, 'package.json'), '{"type":"module"}')
  const baseline = await import(pathToFileURL(join(temp, src, 'answer/message.ts')))
  const oldPrompt = await import(pathToFileURL(join(temp, src, 'answer/prompt.ts')))
  const self = { name: 'Bob', username: 'fixturebot', fbid: 'bot', names: ['Bob', 'Finch'] }
  const people = ['Ada', 'Max'].map(name => ({
    fbid: name,
    username: name,
    full_name: name,
    nickname: null,
  }))
  const rows = Array.from({ length: 43 }, (_, i) => ({
    id: i,
    ts: i * 60000,
    sender: people[i % 2].fbid,
    reply_to: null,
    withBot: false,
    text: i === 0 ? 'Original picnic: Thursday.' : 'Fixture message ' + i,
  }))
  const cases = [
    ['ordinary', 'Ada', 'nice one'],
    ['historical', 'Max', 'who changed the picnic date?'],
    ['summary refresh', 'Max', 'when is the picnic?'],
    ['quoted correction', 'Ada', 'still true?'],
  ]
  const generated = cases.map(([label, asker, request], i) => {
    const at = ts =>
      new Date(ts < 86400000 ? ts : 86400000 + 60000 * i)
        .toISOString()
        .slice(0, 16)
        .replace('T', ' ')
    const log = new ChatLog(rows.slice(0, 40 + i), people, at)
    const options = {
      log,
      at,
      self,
      asker,
      request,
      members: new Set(['Ada', 'Max']),
      edited: i === 3,
      quiet: i === 0,
      quoted:
        i === 3 ? { sender: 'Max', text: 'The corrected date is Friday.', media: 37 } : undefined,
      notes: 'name,note\npicnic,Bring the blue blanket.',
      reference: 'Picnic moved to Friday (0/2).',
      about: 'name,about\nAda,Organizes the picnic.',
      tasks: 'when,task\nFriday,bring blanket',
      summary: 'node,text\n0/2,' + (i >= 2 ? 'Updated: Friday' : 'Picnic date changed'),
    }
    const before = baseline.buildInput(options)
    assert.equal(buildInput({ ...options, variant: 'control' }), before)
    const after = process.argv.includes('--baseline-control') ? before : buildInput(options)
    // A permutation of intact data sections preserves counts, timestamps, quoted media and CSV.
    assert.deepEqual(after.split('\n\n').sort(), before.split('\n\n').sort(), label)
    assert.ok(after.endsWith(request))
    return { label, before, after }
  })
  const group = { text: 'Keep dates explicit.' }
  const voice = 'Casual, with short replies.'
  for (const persona of [undefined, { name: 'Finch', text: 'Dry and precise.' }]) {
    const actor = persona ? { ...self, name: persona.name } : self
    assert.equal(
      systemPrompt(actor, group, voice, persona).replace(
        /# What you have[\s\S]*?# How to work/,
        '# How to work',
      ),
      oldPrompt
        .systemPrompt(actor, group, voice, persona)
        .replace(/# What you have[\s\S]*?# How to work/, '# How to work'),
    )
  }
  const comparisons = generated
    .slice(1)
    .map((item, i) => ({
      from: generated[i].label,
      to: item.label,
      baselinePrefixBytes: shared(generated[i].before, item.before),
      candidatePrefixBytes: shared(generated[i].after, item.after),
      baselineInputBytes: Buffer.byteLength(item.before),
      candidateInputBytes: Buffer.byteLength(item.after),
    }))
  console.table(comparisons)
  assert.ok(
    comparisons.every(x => x.candidatePrefixBytes > x.baselinePrefixBytes),
    'Changing time, asker, history or summary must retain more shared context than the baseline',
  )
  await mkdir('docs/verification/instagram-agent/artifacts', { recursive: true })
  await writeFile(
    artifact,
    JSON.stringify(
      {
        baseline: revision,
        comparisons,
        personaAndGroupInstructions: 'unchanged',
        fullInputSections: 'unchanged',
      },
      null,
      2,
    ) + '\n',
  )
} finally {
  await rm(temp, { recursive: true, force: true })
}
