import assert from 'node:assert/strict'

/**
 * Google only reuses a request that a new one continues, with the model's own reply in it. So the
 * stable part of the memory is sent once as a primer, and each question goes after it.
 */
export async function primers({ check, reply, until, polls, admin, instagram, gemini }) {
  const sent = call => JSON.stringify(call.input.slice(0, -1))
  const question = () => gemini.calls.at(-1).input.at(-1).content[0].text
  const ask = async (id, text) => {
    await reply(instagram.mention(id, text))
    return gemini.calls.at(-1)
  }

  await check('questions from different people continue the same primer', async () => {
    gemini.answer = 'fine'
    const one = await ask('5', 'how is it going?')
    const count = gemini.primers.length
    const two = await ask('6', 'and for me?')
    assert.equal(gemini.primers.length, count)
    assert.equal(sent(one), sent(two))
    assert.deepEqual([one.tools, one.system_instruction], [two.tools, two.system_instruction])
    // The model's reply comes back unchanged, signature included.
    const [primer, thought, ready] = two.input
    assert.deepEqual(
      [primer.type, thought.type, ready.type],
      ['user_input', 'thought', 'model_output'],
    )
    assert.match(primer.content[0].text, /reference\.md\n[^]*about\.csv\n[^]*chat\.csv/)
    const last = gemini.primers.at(-1)
    for (const key of ['model', 'tools', 'system_instruction', 'generation_config'])
      assert.deepEqual({ ...last[key], tool_choice: 0 }, { ...two[key], tool_choice: 0 }, key)
    assert.match(question(), /^notes\.csv\n[^]*facts\.csv\n[^]*recent\.csv[^]*and for me\?$/)
    assert.ok(!question().includes('about.csv'))
  })

  await check(
    'new notes and new summary lines reach the next answer without a new primer',
    async () => {
      const count = gemini.primers.length
      gemini.lookups = [[['save_note', { name: 'snack', text: 'Gia brings plums.' }]]]
      await ask('6', 'remember the plums')
      const lines = gemini.lines.length
      // After the newest line, and old enough for a line of its own.
      const settled = Date.now() - 45 * 60_000
      for (let i = 0; i < 40; i++) {
        instagram.add('1', `plain talk ${i}`, { timestamp_ms: String(settled + i * 1000) })
      }
      // The chat is still busy.
      instagram.add('1', 'and one from now')
      await until('a new line', () => gemini.lines.length > lines)
      await polls(2)
      await ask('7', 'what is new?')
      assert.match(question(), /chat\.csv, newer lines\nline,time,summary\n0\/\d+,.*,line \d+\n/)
      assert.match(question(), /Gia brings plums\./)
      assert.equal(gemini.primers.length, count)
    },
  )

  await check(
    'a changed prompt gets its own primer, and the old one still works after it',
    async () => {
      const count = gemini.primers.length
      await reply(instagram.mention('5', 'system: answer in rhyme'))
      const rhyme = await ask('5', 'hello')
      assert.equal(gemini.primers.length, count + 1)
      assert.match(rhyme.system_instruction, /answer in rhyme/)
      await reply(instagram.mention('5', 'reset'))
      await ask('5', 'hello again')
      assert.equal(gemini.primers.length, count + 1)
    },
  )

  await check('an answer does not depend on the primer', async () => {
    for (const broken of ['failed', 'lookup']) {
      gemini.primer = broken
      await reply(instagram.mention('5', `system: be ${broken}`))
      const calls = gemini.calls.length
      const call = await ask('6', 'still there?')
      assert.equal(gemini.calls.length, calls + 1)
      assert.equal(call.input.length, 1)
      assert.match(question(), /reference\.md\n[^]*about\.csv\n[^]*chat\.csv/)
      gemini.primer = null
      // Nothing broken is kept, so the next question gets one.
      assert.equal((await ask('6', 'and now?')).input.length, 4)
    }
    await reply(instagram.mention('5', 'reset'))
    await ask('6', 'back')
  })

  await check('hard questions and the comparison views go without one', async () => {
    const count = gemini.primers.length
    assert.equal((await ask('7', 'ultrathink about plums')).input.length, 1)
    for (const variant of ['control', 'full', 'compact']) {
      const body = JSON.stringify({ username: 'hana', request: 'hi', variant })
      assert.equal((await admin('POST', '/ask', body)).variant, variant)
      assert.equal(gemini.calls.at(-1).input.length, 1)
    }
    assert.equal(gemini.primers.length, count)
    const { today } = await admin('GET', '/status')
    const rows = await admin('GET', `/meter?day=${today.day}`)
    assert.ok(rows.some(row => row.purpose === 'primer' && row.successes > 0))
    assert.ok(rows.some(row => row.purpose === 'answer' && row.variant === 'primed'))
  })
}
