import assert from 'node:assert/strict'

/** Checks of which messages Bob answers, which he only reacts to, and how they show in the log. */
export async function mentions({ check, reply, until, polls, instagram, gemini, admin }) {
  await check('replying to the bot counts as a mention', async () => {
    const own = instagram.messages.findLast(message => message.sender_fbid === '900')
    await reply(instagram.add('1', 'are you sure?', { replied_to_message_id: own.message_id }))
    assert.match(
      gemini.first(),
      /your_name,Bob\n[\s\S]*asker_replies_to,Bob\nmessage_replied_to,"Sunday 8am, bo/,
    )
  })
  await check('a message that says bob gets an answer and one fitting reaction', async () => {
    const answered = message => instagram.sends.some(sent => sent.replyTo === message.message_id)
    gemini.emoji = '😭\n'
    const named = instagram.add('2', "BOB's lowk funny")
    const other = instagram.add('3', 'bobby and @bob.smith went to the kebobs')
    await until('a reaction', () => instagram.reactions.length === 1)
    gemini.emoji = 'none'
    instagram.add('2', 'my uncle Bob is here')
    await until('a look', () => gemini.reactions.length === 2)
    // Instagram may refuse one. The bot leaves it and goes on.
    Object.assign(instagram, { refuseReactions: true })
    gemini.emoji = '👀'
    const refused = instagram.add('2', 'hi bob')
    await until('a refusal', () => instagram.reactions.length === 2)
    instagram.refuseReactions = false
    await polls(3)
    assert.deepEqual(instagram.reactions, [
      { id: named.message_id, emoji: '😭', thread: '777', status: 'created' },
      { id: refused.message_id, emoji: '👀', thread: '777', status: 'created' },
    ])
    assert.equal(gemini.reactions.length, 3)
    assert.ok(!gemini.reactions[0].input[0].content[0].text.includes('uncle'))
    assert.ok(answered(named) && answered(refused) && !answered(other))
    assert.equal((await admin('GET', '/status')).lastError, null)
  })
  await check('a thread that contains bob is answered, all the way down', async () => {
    const under = (sender, text, parent) =>
      instagram.add(sender, text, { replied_to_message_id: parent.message_id })
    const first = instagram.add('5', 'nah bob got a point tho')
    await reply(first)
    const second = under('6', 'he does not', first)
    await reply(second)
    const laugh = under('4', '😂😂', second)
    await polls(2)
    const third = under('3', 'wait why not', laugh)
    await reply(third)
    assert.ok(!instagram.sends.some(sent => sent.replyTo === laugh.message_id))
    const plain = instagram.add('5', 'dinner?')
    await polls(2)
    const other = under('6', 'yes', plain)
    await polls(3)
    assert.ok(!instagram.sends.some(sent => sent.replyTo === other.message_id))
  })
  await check('it can say nothing to a message that does not tag it', async () => {
    gemini.answer = 'PASS'
    const calls = gemini.calls.length
    const banter = instagram.add('5', 'bob is wild')
    await until('a look', () => gemini.calls.length > calls)
    assert.match(gemini.first(), /\nmay_stay_quiet,yes\n/)
    await polls(3)
    assert.ok(!instagram.sends.some(sent => sent.replyTo === banter.message_id))
    const { waiting, lastAnswerError } = await admin('GET', '/status')
    assert.deepEqual([waiting, lastAnswerError], [0, null])
    gemini.answer = 'here'
    await reply(instagram.mention('6', 'you there?'))
    assert.ok(!gemini.first().includes('may_stay_quiet'))
  })
  await check('an emoji is due again after four messages without one', async () => {
    const due = () => /\nemoji,(.*)\n/.exec(gemini.first())[1]
    gemini.answer = 'brutal 💀'
    await reply(instagram.mention('6', 'rate my day'))
    gemini.answer = 'plain words'
    for (let i = 0; i < 4; i++) {
      await reply(instagram.mention(String(5 + i), `and mine? ${i}`))
      assert.equal(due(), 'not this time')
    }
    await reply(instagram.mention('6', 'last one'))
    assert.equal(due(), 'due')
  })
  await check('the log has its own answers, and a catch-up skips questions to it', async () => {
    const plain = instagram.add('2', 'heading out now')
    await polls(2)
    gemini.answer = 'Answer one.'
    const asked = instagram.mention('2', 'and now?')
    await reply(asked)
    await polls(2)
    // Adding to a question counts as asking the bot.
    await reply(
      instagram.add('1', 'lol same question', { replied_to_message_id: asked.message_id }),
    )
    const banter = instagram.add('3', 'same', { replied_to_message_id: plain.message_id })
    await polls(2)
    assert.ok(!instagram.sends.some(send => send.replyTo === banter.message_id))
    await reply(instagram.mention('2', 'and the time?'))
    const input = gemini.first()
    const log = input.split('recent.csv')[1].split('\n\n')[0]
    const id = text => new RegExp(`^(\\d+),.*${text}`, 'm').exec(log)?.[1]
    const question = id('and now\\?')
    assert.match(log, new RegExp(`,Bob,${question},Answer one\\.$`, 'm'))
    assert.match(log, new RegExp(`,Ana Lima,${question},lol same question$`, 'm'))
    assert.ok(!log.includes('and the time'))
    // Questions to the bot do not count as having read the chat.
    const after = log.split(plain.text_body)[1].trim().split('\n').length
    assert.match(input, new RegExp(`messages_after_asker_last_wrote,${after}\n`))
  })
}
