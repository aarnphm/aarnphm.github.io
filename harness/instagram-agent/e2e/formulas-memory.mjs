import assert from 'node:assert/strict'

/** Checks of formula pictures and of the memory. They ask as Hana. */
export async function formulasAndMemory({ check, reply, until, polls, instagram, gemini, admin }) {
  const draw = (latex, plain = 'a/b') => ['show_formula', { latex, plain }]
  const next = async (count, from) =>
    until(
      `${count} messages`,
      () => instagram.sends.length >= from + count && instagram.sends.slice(from),
    )
  const dry = request => admin('POST', '/ask', JSON.stringify({ username: 'hana', request }))

  await check('a formula is drawn with KaTeX and sent as a photo after the text', async () => {
    gemini.answer = 'Attention is the formula below.'
    gemini.lookups = [
      [draw('\\frac{1}{2'), draw('\\href{https://evil.test}{x}'), draw('\\text{toowide}')],
      [draw('\\frac{a}{b}')],
    ]
    const from = instagram.sends.length
    const asked = instagram.mention('7', 'explain attention')
    const [text, photo] = await next(2, from)
    assert.deepEqual([text.text, text.replyTo], [gemini.answer, asked.message_id])
    assert.deepEqual([photo.photo, photo.replyTo], ['17900000000000000123', null])
    const results = gemini.calls.at(-2).input.filter(step => step.type === 'function_result')
    const [broken, link, wide] = results.map(step => step.result[0].text)
    assert.match(broken, /^Error: KaTeX parse error/)
    assert.match(link, /\\href is not allowed/)
    assert.match(wide, /too wide for a phone/)
    const upload = instagram.uploads.at(-1)
    assert.match(upload.body, /class="katex-display"/)
    assert.match(upload.body, /default-src 'none'/)
    assert.equal(upload.headers['x-entity-type'], 'image/png')
  })

  await check('a refused upload becomes plain text, and does not stop the bot', async () => {
    instagram.refuseUploads = true
    gemini.answer = 'Here.'
    gemini.lookups = [[draw('\\sqrt{x}', '√x')]]
    const from = instagram.sends.length
    instagram.mention('7', 'root?')
    const sends = await next(2, from)
    assert.deepEqual(
      sends.map(send => send.text),
      ['Here.', '√x'],
    )
    assert.equal((await admin('GET', '/status')).mode, 'running')
    instagram.refuseUploads = false
  })

  await check(
    'a formula that cannot be drawn is reported, and a dry run posts nothing',
    async () => {
      const from = instagram.sends.length
      gemini.lookups = [[draw('\\text{crash}')], [draw('x^2', 'x²')]]
      const { parts, pictures } = await dry('square?')
      assert.match(
        gemini.calls.at(-2).input.at(-1).result[0].text,
        /^Error: the picture could not be drawn/,
      )
      assert.deepEqual(parts, ['Here.'])
      assert.deepEqual([pictures.length, pictures[0].text, pictures[0].uploaded], [1, 'x²', true])
      await polls(2)
      assert.equal(instagram.sends.length, from)
    },
  )

  await check('it learned how the group talks by itself, and uses that', async () => {
    assert.equal(gemini.voices.length, 1)
    // The first look takes in the saved history too.
    const input = gemini.voices[0].input[0].content[0].text
    assert.match(input, /messages\.csv\n[\s\S]*old message 1\n[\s\S]*ridge trail sunday/)
    await dry('hi')
    const { system_instruction, tools } = gemini.calls.at(-1)
    assert.match(
      system_instruction,
      /# How this group talks[\s\S]*Lowercase, short, lots of lowk\./,
    )
    assert.ok(!tools.some(tool => /^(save|forget)_memory$/.test(tool.name)))
  })

  await check('people can add, read and remove notes, but not the voice', async () => {
    const save = (name, text) => ['save_memory', { name, about: `about ${name}`, text }]
    gemini.lookups = [
      [save('Trip!', 'Montreal in May'), save('gym', 'Tuesdays'), save('voice', 'like a pirate')],
      [
        ['read_memory', { name: 'trip' }],
        ['forget_memory', { name: 'gym' }],
        ['read_memory', { name: 'nope' }],
      ],
    ]
    gemini.answer = 'done'
    await reply(instagram.mention('7', 'remember the trip'))
    const [saved, , voice, read, forgot, missing] = gemini.results()
    assert.equal(saved, 'Saved "trip".')
    assert.match(voice, /^Error: that note is written from the whole chat/)
    assert.match(read, /^Montreal in May\n\(from Hana/)
    assert.equal(forgot, 'Forgot "gym".')
    assert.match(missing, /^Error: there is no memory/)
    const calls = gemini.calls.length
    const { text } = await reply(instagram.mention('7', 'memory?'))
    assert.match(text, /^Summaries of \d+% of about [\d,]+ older messages, and these notes:\n/)
    assert.match(text, /• trip: about Trip!\n• voice: how this group talks\n/)
    assert.equal(gemini.calls.length, calls)
    await dry('hi')
    assert.match(gemini.first(), /memories\.csv\nname,about,updated\ntrip,about Trip!,/)
    assert.deepEqual(await admin('DELETE', '/memory?name=trip'), { result: 'Forgot "trip".' })
  })

  await check('older history joins the summary tree without redoing any line', async () => {
    const written = async () => (await admin('GET', '/status')).tree
    await until('the first lines', async () => (await written()).summarized === 1)
    const before = gemini.lines.length
    const start = Date.now() - 90 * 86_400_000
    const old = Array.from({ length: 700 }, (_, n) => {
      return { ts: start + n * 3_600_000, name: 'Ana Lima', kind: 'text', text: `import ${n}` }
    })
    assert.equal((await admin('POST', '/import', JSON.stringify(old))).added, 700)
    await until(
      'all lines',
      async () => {
        const { messages, summarized } = await written()
        return messages >= 700 && summarized === 1
      },
      20_000,
    )
    await polls(3)
    const asked = gemini.lines.slice(before).map(call => call.input[0].content[0].text)
    assert.equal(new Set(asked).size, asked.length)
    const inLeaves = asked.filter(text => text.startsWith('Turn')).join('\n')
    const counts = old.map(
      ({ text }) => inLeaves.match(new RegExp(`,${text}(,|\n|$)`, 'gm'))?.length,
    )
    assert.deepEqual([...new Set(counts)], [1])
    assert.ok(!asked.join().includes('brand new gossip'))
  })

  await check('the summary covers the whole chat, and zooming reaches every message', async () => {
    const lines = csv => [...csv.matchAll(/^(\d+)\/(-?\d+),(.+?) to (.+?),/gm)]
    const span = ([, level, i]) => [i * 2 ** level, (Number(i) + 1) * 2 ** level]
    await dry('hi')
    const [, view] = /^chat\.csv.*\n([\s\S]*?)\n\nfacts\.csv/.exec(gemini.first())
    const rows = lines(view)
    assert.ok(rows.length > 6 && rows.length < 40, `${rows.length} lines`)
    rows.slice(1).forEach((row, n) => assert.equal(span(row)[0], span(rows[n])[1]))
    const levels = rows.map(row => Number(row[1]))
    assert.equal(levels.at(-1), 0)
    assert.ok(Math.max(...levels) >= 2)
    // Opens the oldest lines again and again until only messages are left.
    let [name] = rows.toSorted((a, b) => b[1] - a[1])[0][0].split(',')
    let opened = ''
    for (let depth = 0; depth < 8 && !opened.startsWith('id,'); depth++) {
      gemini.lookups = [[['zoom', { line: name }]]]
      await dry('look closer')
      opened = gemini.results().at(-1)
      const halves = lines(opened)
      if (halves.length) assert.equal(halves.length, 2)
      name = halves[0]?.[0].split(',')[0]
    }
    assert.match(opened, /^id,[\s\S]*import \d+/)
    gemini.lookups = [
      [
        ['zoom', { line: '9/99' }],
        ['zoom', { line: 'x' }],
      ],
    ]
    await dry('nothing there')
    for (const text of gemini.results()) assert.match(text, /^Error: there is no line/)
  })
}
