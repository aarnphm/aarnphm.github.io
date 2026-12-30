import assert from 'node:assert/strict'

const local = ts =>
  new Intl.DateTimeFormat('sv-SE', {
    timeZone: 'America/Toronto',
    dateStyle: 'short',
    timeStyle: 'short',
  }).format(ts)

/** Checks of what Bob does later, how hard it thinks, and messages that only say its name. */
export async function tasks({ check, reply, until, polls, instagram, gemini, admin }) {
  /** The current minute counts as "now", so a task for it runs at once. */
  const thisMinute = async () => {
    const left = 60_000 - (Date.now() % 60_000)
    if (left < 2000) await new Promise(done => setTimeout(done, left))
    return local(Date.now())
  }
  const list = async () => (await reply(instagram.mention('8', 'tasks?'))).text
  /** What is posted without being a reply. */
  const posted = text => instagram.sends.find(sent => sent.text === text && !sent.replyTo)

  await check('a daily task runs when it is due, on its own, and again tomorrow', async () => {
    const at = await thisMinute()
    gemini.answer = 'daily standup'
    gemini.lookups = [
      [
        ['schedule_task', { task: 'too late', at: '2020-01-01 10:00' }],
        ['schedule_task', { task: 'no such time', at: 'tomorrow' }],
        ['schedule_task', { task: 'Post the plan for Ana', at, repeat: 'daily' }],
      ],
    ]
    const asked = instagram.mention('6', 'post the plan every day')
    await reply(asked)
    const [past, vague, done] = gemini.results()
    assert.match(past, /^Error: that time has passed/)
    assert.match(vague, /^Error: at has to look like/)
    assert.equal(done, `Scheduled for ${at}, then daily.`)
    await until('the task', () => posted('daily standup'))
    assert.match(gemini.first(), /asker_replies_to,Gia\nmessage_replied_to,@a.box.of._ post the/)
    assert.ok(gemini.first().endsWith(`: (scheduled task, due ${at}) Post the plan for Ana`))
    // A task cannot set more tasks.
    const names = gemini.calls.at(-1).tools.map(tool => tool.name)
    assert.ok(names.includes('search_chat') && !names.includes('schedule_task'))
    const time = at.slice(11)
    const next = `${local(Date.now() + 86_400_000).slice(0, 10)} ${time}`
    assert.equal(
      await list(),
      `Scheduled:\n1. ${next}, daily (Gia): Post the plan for Ana\nTell me which one to cancel or change.`,
    )
    await polls(3)
    assert.equal(instagram.sends.filter(sent => sent.text === 'daily standup').length, 2)
  })
  await check('a changed request replaces its task, and a task can be cancelled', async () => {
    const at = local(Date.now() + 3 * 86_400_000)
    gemini.lookups = [
      [
        ['cancel_task', { id: 1 }],
        ['schedule_task', { task: 'old wording', at }],
      ],
    ]
    const asked = instagram.mention('6', 'remind us in three days')
    await reply(asked)
    assert.match(await list(), /\n\d+\. \S+ \S+ \(Gia\): old wording\n/)
    gemini.answer = 'changed'
    gemini.lookups = [[['schedule_task', { task: 'new wording', at, repeat: 'monthly' }]]]
    instagram.edit(asked, '@a.box.of._ remind us in three days, every month')
    await until('a new answer', () => instagram.sends.some(sent => sent.text === 'changed'))
    const now = await list()
    assert.ok(now.includes('new wording') && !now.includes('old wording'))
    const id = Number(/(\d+)\. .*new wording/.exec(now)[1])
    gemini.lookups = [[['cancel_task', { id }]]]
    await reply(instagram.mention('9', 'cancel that'))
    assert.match(await list(), /^Nothing is scheduled/)
  })
  await check('a reminder arrives even when Gemini does not', async () => {
    const at = await thisMinute()
    gemini.answer = 'ok, later'
    gemini.failTasks = true
    gemini.lookups = [[['schedule_task', { task: 'Remind Ana to book', at }]]]
    const asked = instagram.mention('9', 'remind ana')
    await reply(asked)
    await until(
      'the task itself',
      () => posted("It's time for this, set by Jo: Remind Ana to book"),
      15_000,
    )
    gemini.failTasks = false
  })
  await check('ultrathink sends a quick line first, then a harder answer', async () => {
    Object.assign(gemini, { answer: 'deep', delay: 300 })
    const asked = instagram.mention('9', 'plan the trip ULTRATHINK please')
    const answers = () => instagram.sends.filter(sent => sent.replyTo === asked.message_id)
    await until('the quick line', () => answers().length === 1)
    await until('the answer', () => answers().length === 2)
    gemini.delay = 0
    assert.deepEqual(
      answers().map(sent => sent.text),
      ['warming up', 'deep'],
    )
    const { thinking_level, max_output_tokens } = gemini.calls.at(-1).generation_config
    assert.deepEqual([thinking_level, max_output_tokens], ['high', 32_768])
    assert.match(gemini.first(), /: plan the trip\s+please$/)
  })
  await check('a message that only says its name works like a tag', async () => {
    gemini.answer = 'all good'
    const asked = instagram.add('7', 'Bob u good g?')
    assert.equal((await reply(asked)).text, 'all good')
    assert.equal(gemini.calls.at(-1).generation_config.thinking_level, 'medium')
    assert.match((await reply(instagram.add('7', 'bob, usage?'))).text, /^Today: /)
  })
  await check('it reacts to all of one person until it is told to stop', async () => {
    const reacting = async emoji => {
      gemini.lookups = [[['keep_reacting', { username: '@Hana', emoji }]]]
      await reply(instagram.mention('9', 'react to hana'))
      return gemini.results()[0]
    }
    assert.match(await reacting('x'), /^Error: that is not an emoji/)
    assert.equal(await reacting('🫡'), 'Reacting with 🫡 for the next 24 hours.')
    await new Promise(done => setTimeout(done, 5))
    const looks = gemini.reactions.length
    const plain = instagram.add('7', 'on my way')
    await until('it', () =>
      instagram.reactions.some(r => r.id === plain.message_id && r.emoji === '🫡'),
    )
    assert.equal(gemini.reactions.length, looks)
    assert.equal(await reacting(''), 'Stopped.')
    const later = instagram.add('7', 'here')
    await polls(3)
    assert.ok(!instagram.reactions.some(({ id }) => id === later.message_id))
    assert.equal((await admin('GET', '/status')).lastError, null)
  })
}
