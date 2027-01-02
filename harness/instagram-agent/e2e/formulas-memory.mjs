import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { join } from 'node:path'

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
    assert.match(
      input,
      /messages\.csv \(Bob is @a\.box\.of\._\)\n[\s\S]*old message 1\n[\s\S]*ridge trail sunday/,
    )
    await dry('hi')
    const { system_instruction, tools } = gemini.calls.at(-1)
    assert.match(
      system_instruction,
      /# How this group talks[\s\S]*Lowercase, short, lots of lowk\./,
    )
    assert.ok(!tools.some(tool => /^(save|forget)_note$/.test(tool.name)))
  })

  await check('people can add and remove notes, which every answer starts with', async () => {
    const save = (name, text) => ['save_note', { name, text }]
    gemini.lookups = [
      [save('Trip!', 'Montreal in May'), save('gym', 'Tuesdays'), save('long', 'x'.repeat(400))],
      [
        ['forget_note', { name: 'gym' }],
        ['forget_note', { name: 'nope' }],
      ],
    ]
    gemini.answer = 'done'
    await reply(instagram.mention('7', 'remember the trip'))
    assert.deepEqual(gemini.results(), [
      'Saved "trip".',
      'Saved "gym".',
      'Error: keep it under 300 characters.',
      'Forgot "gym".',
      'Error: there is no note called "nope".',
    ])
    const calls = gemini.calls.length
    const { text } = await reply(instagram.mention('7', 'memory?'))
    assert.match(text, /^I have summaries of \d+% of about [\d,]+ older messages/)
    assert.match(text, /\n• trip: Montreal in May\n/)
    assert.equal(gemini.calls.length, calls)
    await dry('hi')
    assert.match(gemini.first(), /notes\.csv\nname,note,by,date\ntrip,Montreal in May,Hana/)
    const { voice, notes } = await admin('GET', '/memory')
    assert.equal(voice, 'Lowercase, short, lots of lowk.')
    assert.deepEqual(
      notes.map(note => note.name),
      ['trip'],
    )
  })

  await check('it keeps a note about each person, until they ask to be forgotten', async () => {
    const people = async () => (await admin('GET', '/memory')).people
    const about = async name => (await people()).find(person => person.name === name)?.about
    await until('a note about Bo', () => about('Bo Tran'))
    const [first] = gemini.abouts.filter(({ about }) => about === 'Bo Tran')
    assert.match(first.text, /Your note so far:\n\(none\)[\s\S]*,Bo Tran,,old message \d+\n/)
    assert.ok(!gemini.abouts.some(({ about }) => about === 'box'))
    // Hana wrote little, and a few lines are not enough to know someone by.
    assert.equal(await about('Hana'), undefined)
    await dry('hi')
    assert.match(gemini.first(), /about\.csv\nname,about\n[\s\S]*Bo Tran,Bo Tran note \d+\n/)

    // A question that arrives while a note is being written does not wait for it.
    gemini.learningDelay = 1500
    for (let i = 0; i < 12; i++) instagram.add('7', `hana says ${i}`)
    await until('a start', () => gemini.abouts.some(({ about }) => about === 'Hana'))
    const began = Date.now()
    await reply(instagram.mention('3', 'usage?'))
    assert.ok(Date.now() - began < 1000, 'the question waited')
    assert.equal(await about('Hana'), undefined)
    gemini.learningDelay = 0
    await until('a note about Hana', () => about('Hana'))
    gemini.lookups = [[['keep_note_about_asker', { keep: false }]]]
    await reply(instagram.mention('7', 'forget me'))
    assert.equal(await about('Hana'), undefined)
    const asked = gemini.abouts.length
    for (let i = 0; i < 30; i++) instagram.add('7', `hana again ${i}`)
    await polls(6)
    assert.equal(gemini.abouts.slice(asked).filter(({ about }) => about === 'Hana').length, 0)
    const { people: rewritten, reference } = await admin('POST', '/voice')
    assert.deepEqual(reference, ['## Plans', `- page ${gemini.pages.length} (0/0)`])
    assert.match(
      gemini.pages.at(-1),
      /Write nothing about: Hana\.[\s\S]*line,time,summary\n\d+\/-?\d+,/,
    )
    await dry('hi')
    assert.match(gemini.first(), /reference\.md\n## Plans\n- page \d+ \(0\/0\)/)
    assert.ok(rewritten.some(person => person.name === 'Bo Tran'))
    assert.ok(!rewritten.some(person => person.name === 'Hana'))
  })

  await check('the memory can be drawn as a tree', async () => {
    const input = JSON.stringify(await admin('GET', '/memory?drawn'))
    const draw = (...args) =>
      execFileSync('python3', [join(import.meta.dirname, '../pretty-memory.py'), ...args], {
        input,
      }).toString()
    const whole = draw()
    assert.match(whole, /Reference page\n  ## Plans\n  - page \d+/)
    const { tree } = JSON.parse(input)
    for (const { line, seen } of tree) {
      if (seen) assert.ok(whole.includes(`● ${line}  `), `${line} is missing`)
    }
    const parent = tree.find(({ line }) => line.startsWith('1/')).line
    assert.match(draw(parent), /^└─ [●○] 1\/-?\d+ [\s\S]*\n   ├─ [●○] 0\/[\s\S]*\n   └─ [●○] 0\//)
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
    await admin(
      'POST',
      '/ask',
      JSON.stringify({ username: 'hana', request: 'hi', variant: 'full' }),
    )
    const [, view] = /(?:^|\n\n)chat\.csv[^\n]*\n([\s\S]*?)\n\n/.exec(gemini.first())
    assert.equal((await admin('GET', '/memory')).tree.join('\n'), view)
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
  await check('changing the asker reuses the complete stored-memory prefix', async () => {
    const ask = async (username, request) => {
      await admin('POST', '/ask', JSON.stringify({ username, request, variant: 'full' }))
      return gemini.calls.at(-1)
    }
    const before = await ask('hana', 'who was there last month?')
    const after = await ask('bo', 'what time did we meet last month?')
    assert.equal(after.system_instruction, before.system_instruction)
    assert.deepEqual(after.tools, before.tools)
    const [first, second] = [before, after].map(call => call.input[0].content[0].text)
    const tree = (await admin('GET', '/memory')).tree.join('\n')
    assert.ok(tree.length > 0)
    const end = first.indexOf(tree) + tree.length
    assert.ok(first.startsWith('notes.csv\n') && first.includes(tree))
    const prefix = first.slice(0, end)
    assert.ok(prefix.includes('reference.md\n') && prefix.includes('about.csv\n'))
    assert.equal(second.slice(0, end), prefix)
    assert.match(first.slice(end), /asker,Hana\n/)
    assert.match(second.slice(end), /asker,Bo Tran\n/)
    assert.ok(second.endsWith('what time did we meet last month?'))
  })
}
