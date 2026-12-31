import assert from 'node:assert/strict'

const ask = (admin, variant) =>
  admin(
    'POST',
    '/ask',
    JSON.stringify({ username: 'hana', request: 'what happened last month?', variant }),
  )

export async function compareMemory({ check, admin, gemini }) {
  await check(
    'compact keeps Bob and every date range, with original messages reachable',
    async () => {
      await ask(admin, 'full')
      const full = gemini.calls.at(-1)
      await ask(admin, 'compact')
      const compact = gemini.calls.at(-1)
      assert.equal(compact.system_instruction, full.system_instruction)
      assert.deepEqual(compact.tools, full.tools)
      assert.equal(compact.model, full.model)
      const directory = call =>
        call.input[0].content[0].text.split('\n\n').find(section => section.startsWith('chat.csv'))
      const leaves = call =>
        [...directory(call).matchAll(/^(\d+)\/(-?\d+),/gm)].flatMap(([, level, i]) =>
          Array.from({ length: 2 ** level }, (_, n) => i * 2 ** level + n),
        )
      assert.ok(directory(compact).length < directory(full).length)
      assert.deepEqual(leaves(compact), leaves(full))
      const first = directory(compact).split('\n')[2].split(',')[0]
      let line = first
      for (let n = 0; n < 10; n++) {
        gemini.lookups = [[['zoom', { line }]]]
        await ask(admin, 'compact')
        const result = gemini.results().at(-1)
        if (result.startsWith('id,')) {
          assert.match(result, /import 0\b/)
          return
        }
        line = result.split('\n')[1].split(',')[0]
      }
      assert.fail('oldest message was unreachable')
    },
  )
  await check('meter separates raw tokens, retries, model, context and helper work', async () => {
    const meter = async () => (await admin('GET', '/status')).meter
    const first = rows =>
      rows.find(
        row => row.purpose === 'dry-run' && row.variant === 'compact' && row.phase === 'first',
      )
    const before = first(await meter()) ?? {}
    const usage = gemini.usage
    try {
      gemini.failures = 1
      gemini.usage = {
        total_input_tokens: 8000,
        total_cached_tokens: 6000,
        total_output_tokens: 50,
        total_thought_tokens: 80,
        total_tool_use_tokens: 200,
        grounding_tool_count: [{ type: 'google_search', count: 2 }],
      }
      const answer = await ask(admin, 'compact')
      const rows = await meter()
      const after = first(rows)
      assert.equal(after.model, 'gemini-helium')
      for (const [field, expected] of Object.entries({
        attempts: 2,
        successes: 1,
        unknown: 1,
        input: 8000,
        cached: 6000,
        output: 50,
        thought: 80,
        tool: 200,
        searches: 2,
      })) {
        assert.equal(after[field] - (before[field] ?? 0), expected, field)
      }
      assert.ok(Math.abs(after.usd - (before.usd ?? 0) - 0.032725) < 1e-9)
      assert.ok(Math.abs(answer.usd - 0.032725) < 1e-9)
      for (const purpose of [
        'answer',
        'leaf',
        'merge',
        'voice',
        'profile',
        'reference',
        'media',
        'export',
      ]) {
        assert.ok(
          rows.some(row => row.purpose === purpose && row.successes > 0),
          purpose,
        )
      }
    } finally {
      gemini.usage = usage
      gemini.failures = 0
    }
  })
}

export async function learningLimit({ check, admin, gemini }) {
  await check('manual learning cannot consume the interactive half of the budget', async () => {
    const usage = gemini.usage
    try {
      gemini.usage = { total_input_tokens: 110_000, total_output_tokens: 0 }
      await ask(admin, 'full')
      gemini.usage = usage
      const before = gemini.voices.length
      const result = await admin('POST', '/voice')
      assert.match(result.error, /budget/)
      assert.equal(gemini.voices.length, before)
      assert.ok((await ask(admin, 'full')).parts.length)
    } finally {
      gemini.usage = usage
    }
  })
}

export async function concurrentLimit({ check, admin, gemini }) {
  await check('two parallel exports cannot claim the last learning allowance twice', async () => {
    const timestamps = [1_600_000_000_000, 1_600_000_001_000]
    await admin(
      'POST',
      '/import',
      JSON.stringify(
        timestamps.map(ts => ({ ts, name: 'Ana Lima', kind: 'photo', text: '[photo]' })),
      ),
    )
    const today = (await admin('GET', '/status')).today
    const usage = gemini.usage
    try {
      gemini.usage = {
        total_input_tokens: Math.floor((today.limitUsd / 2 - today.usd - 0.095) / 0.0000015),
        total_output_tokens: 0,
      }
      await ask(admin, 'full')
      gemini.usage = usage
      const before = gemini.reads.length
      gemini.delay = 200
      const results = await Promise.all(
        timestamps.map(ts =>
          admin(
            'POST',
            '/describe',
            JSON.stringify({ ts, files: [{ type: 'image/jpeg', data: 'YWJj' }] }),
          ),
        ),
      )
      assert.equal(results.filter(r => r.result === 'described').length, 1, JSON.stringify(results))
      assert.ok(results.some(r => /budget/i.test(r.result)))
      assert.equal(gemini.reads.length - before, 1)
      gemini.delay = 0
      const retry = timestamps[results.findIndex(r => r.result !== 'described')]
      assert.equal(
        (
          await admin(
            'POST',
            '/describe',
            JSON.stringify({ ts: retry, files: [{ type: 'image/jpeg', data: 'YWJj' }] }),
          )
        ).result,
        'described',
      )
    } finally {
      gemini.delay = 0
      gemini.usage = usage
    }
  })
}
