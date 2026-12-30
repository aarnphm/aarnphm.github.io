import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import { mkdtempSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { promisify } from 'node:util'

/** Checks of who answers, and of `insta-agent persona`, which runs as it does in a terminal. */
export async function personalities({ check, reply, polls, url, instagram, gemini, admin }) {
  const folder = mkdtempSync(join(tmpdir(), 'instagram-personas-'))
  const at = name => join(folder, `${name}.md`)
  const write = (name, text) => writeFileSync(at(name), text)
  const persona = async (...args) => {
    const script = join(import.meta.dirname, '../persona.py')
    const env = { ...process.env, INSTAGRAM_AGENT_URL: url('/api'), INSTAGRAM_AGENT_TOKEN: 'admin' }
    const run = promisify(execFile)('python3', [script, ...args, '--folder', folder], { env })
    return run.then(
      ({ stdout }) => stdout,
      error => error.stderr,
    )
  }
  const push = (...names) => persona('push', ...names)

  await check('the name someone says picks the personality that answers', async () => {
    const personas = (method, body) => admin(method, '/personas', JSON.stringify(body))
    const active = found => found.filter(persona => persona.active).map(({ name }) => name)
    const say = async (sender, text) => (await reply(instagram.mention(sender, text))).text
    const prompt = () => gemini.calls.at(-1).system_instruction
    const who = () => /^You are ([^,]+), /.exec(prompt())[1]
    assert.match((await personas('POST', { name: 'nobody' })).error, /no personality called/)
    write('Hana bot', 'Loud.')
    write(
      'irene',
      '---\nname: Irene # as people say it\nthinking: low\n---\n\nDry, and says TT a lot.',
    )
    assert.match(await push(), /^added Hana bot\nadded Irene\n\n\* Bob /)
    await polls(2)
    gemini.answer = 'always TT'
    const asked = instagram.add('9', 'yo irene you up?')
    assert.equal((await reply(asked)).text, 'always TT')
    assert.equal(who(), 'Irene')
    assert.match(prompt(), /Right now you are Irene\.[\s\S]*Dry, and says TT a lot\./)
    assert.match(gemini.first(), /your_name,Irene\nyour_names,"Bob, Hana bot, Irene"\n/)
    // The thread stays with whoever was called, until someone says another name.
    await reply(instagram.add('8', 'and now?', { replied_to_message_id: asked.message_id }))
    assert.equal(who(), 'Irene')
    await reply(instagram.add('8', 'bob?', { replied_to_message_id: asked.message_id }))
    assert.equal(who(), 'Bob')
    assert.ok(!prompt().includes('Right now you are'))
    await reply(instagram.add('8', 'hana bot, or irene, go'))
    assert.equal(who(), 'Hana bot')
    // Without a name it is the active one, which only its owner can switch in the chat.
    await say('8', 'hello')
    assert.equal(who(), 'Bob')
    assert.equal(await say('8', 'persona: irene'), 'Only jo can switch my personality.')
    assert.equal(await say('8', 'name: ji-ji'), 'always TT')
    assert.match(
      await say('8', 'persona?'),
      /^Say a name to pick who answers: Bob, Hana bot, Irene/,
    )
    assert.match(await say('9', 'persona: irene'), /^Done\./)
    await polls(2)
    await say('9', 'hello')
    assert.equal(who(), 'Irene')
    assert.match((await personas('DELETE', { name: 'irene' })).error, /in use/)
    assert.deepEqual(active(await personas('POST', { name: 'BOB' })), ['Bob'])
    const left = await personas('DELETE', { name: 'irene' })
    assert.deepEqual(
      left.map(({ name }) => name),
      ['Bob', 'Hana bot'],
    )
    await polls(2)
  })
  await check(
    'a push makes the bot match the files, and a wrong file changes nothing',
    async () => {
      const irene = settings => `---\n${settings}\n---\nDry, and says TT a lot.`
      write('irene', irene('name: Irene'))
      assert.match(await push(), /^added Irene\n/)
      assert.match(await push(), /^nothing changed\n/)
      assert.match(await persona('irene'), /\n\* Irene +gemini-helium +medium /)
      // The active one stays active under its new name, with its new settings.
      write('irene', irene('name: Iggy\nmodel: gemini-4-carbon\nthinking: high'))
      const pushed = await push('irene')
      assert.match(pushed, /^renamed Irene to Iggy\nupdated Iggy \(model, thinking\)\n/)
      assert.match(pushed, /\n\* Iggy +gemini-4-carbon +high /)
      await polls(2)
      const spent = (await admin('GET', '/status')).today.usd
      gemini.answer = 'hey'
      await reply(instagram.mention('7', 'you there?'))
      const { model, generation_config, system_instruction } = gemini.calls.at(-1)
      assert.deepEqual([model, generation_config.thinking_level], ['gemini-4-carbon', 'high'])
      assert.match(system_instruction, /^You are Iggy, /)
      const { lastAnswer, today } = await admin('GET', '/status')
      // It is charged at the price of its own model.
      const { input, cached, output, usd } = lastAnswer
      const price = ((input - cached + cached / 20) * 4 + output * 20) / 1e6
      assert.ok(Math.abs(usd - price) < 1e-9 && today.usd > spent)
      await reply(instagram.mention('7', 'bob?'))
      assert.equal(gemini.calls.at(-1).model, 'gemini-helium')
      // A private test also picks by name.
      const ask = request => admin('POST', '/ask', JSON.stringify({ username: 'gia', request }))
      assert.equal((await ask('bob, hi')).as, 'Bob')
      assert.equal(gemini.calls.at(-1).model, 'gemini-helium')
      assert.equal((await ask('iggy, hi')).as, 'Iggy')
      assert.equal(gemini.calls.at(-1).model, 'gemini-4-carbon')

      renameSync(at('Hana bot'), at('Loud one'))
      const before = await persona()
      for (const [settings, problem] of [
        ['mood: bad', /"mood" is not a setting/],
        ['model: gemini-3-flash', /model can be gemini-helium, /],
        ['model: gemini-hydrogen', /model can be gemini-helium, /],
        ['model: gemini-4-carbon\nthinking: xhigh', /thinking can be low, medium, high with/],
        ['name: Hana', /people say "Hana" about hana, .* Try "Hana bot"/],
        ['name: loud ONE', /Two files are called/],
        ['name: x', /3 to 20 letters/],
      ]) {
        write('irene', irene(settings))
        assert.match(await push(), problem)
      }
      assert.equal(await persona(), before)
      // A renamed file is still the same one, and a deleted file takes its personality with it.
      rmSync(at('irene'))
      const last = await push()
      assert.match(last, /^renamed Hana bot to Loud one\nremoved Iggy, because its file is gone\n/)
      assert.match(last, /\n\* Bob /)
      await persona('remove', 'loud one')
      assert.match(await persona(), /^\* Bob [^\n]+\n$/)
      await polls(2)
    },
  )
  rmSync(folder, { recursive: true })
}
