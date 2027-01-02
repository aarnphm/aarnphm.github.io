import { readFileSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { join } from 'node:path'
import { fakeLive } from './live.mjs'

export const SELF = {
  interop_messaging_user_fbid: '900',
  id: '90',
  username: 'a.box.of._',
  full_name: 'box',
}
const USERS = [
  { interop_messaging_user_fbid: '1', id: '11', username: 'ana', full_name: '⋆⁺₊✶ 𝔸𝕟𝕒 Lima' },
  { interop_messaging_user_fbid: '2', id: '12', username: 'bo', full_name: 'Bo Tran' },
  { interop_messaging_user_fbid: '3', id: '13', username: 'cy', full_name: '' },
  { interop_messaging_user_fbid: '4', id: '14', username: 'eve', full_name: 'Eve' },
  { interop_messaging_user_fbid: '5', id: '15', username: 'finn', full_name: 'Finn' },
  { interop_messaging_user_fbid: '6', id: '16', username: 'gia', full_name: 'Gia' },
  { interop_messaging_user_fbid: '7', id: '17', username: 'hana', full_name: 'Hana' },
  { interop_messaging_user_fbid: '8', id: '18', username: 'ivy', full_name: 'Ivy' },
  { interop_messaging_user_fbid: '9', id: '19', username: 'jo', full_name: 'Jo' },
]
const PAGE = 20

function listen(handler) {
  return new Promise(resolve => {
    const server = createServer(async (request, response) => {
      const chunks = []
      for await (const chunk of request) chunks.push(chunk)
      handler(request, Buffer.concat(chunks).toString(), response)
    })
    server.listen(0, '127.0.0.1', () =>
      resolve({
        server,
        origin: `http://127.0.0.1:${server.address().port}`,
        close: () => server.close(),
      }),
    )
  })
}

/** Serves the inbox page and the three GraphQL documents, and rejects stale tokens or cookies. */
export async function fakeInstagram() {
  const chat = {
    messages: [],
    sends: [],
    reactions: [],
    refuseReactions: false,
    requests: 0,
    /** How often the newest page was asked for. */
    polls: 0,
    rejected: [],
    token: 'dtsg-1',
    csrf: 'csrf-0',
    loseNextResponse: false,
    checkpoint: false,
    /** Posts by number, and every post or file that was asked for. */
    posts: {},
    uploads: [],
    refuseUploads: false,
    /** Web pages by path: { markdown, html, type, status }. */
    pages: {},
    fetched: [],
    add(sender, text, extra = {}) {
      const message = {
        message_id: `m${chat.messages.length + 1}-${Math.random().toString(36).slice(2, 7)}`,
        sender_fbid: sender,
        timestamp_ms: String(Date.now()),
        content: { __typename: 'SlideMessageText', text_body: text },
        text_body: text,
        mentions: [],
        ...extra,
      }
      chat.messages.push(message)
      return message
    },
    mention: (sender, text, extra) =>
      chat.add(sender, `@${SELF.username} ${text}`, {
        mentions: [{ offset: 0, length: 11, profile_range_type: 'PROFILE', user_fbid: '900' }],
        ...extra,
      }),
  }
  /** Changes a message the way someone would in the app. */
  chat.edit = (message, text) => {
    message.text_body = message.content.text_body = text
  }
  const page = end => {
    const from = Math.max(0, end - PAGE)
    return {
      edges: chat.messages
        .slice(from, end)
        .toReversed()
        .map(node => ({ node })),
      page_info: { has_next_page: from > 0, end_cursor: String(from) },
    }
  }
  const server = await listen(async (request, body, response) => {
    chat.requests++
    const json = value => response.end(`for (;;);${JSON.stringify(value)}`)
    if (chat.checkpoint) {
      response.writeHead(302, { location: '/challenge/action/' })
      return response.end()
    }
    const site = chat.pages[request.url]
    if (site) {
      chat.fetched.push(request.url)
      if (request.headers.cookie) chat.rejected.push('a page request carried cookies')
      const markdown = site.markdown && request.headers.accept?.includes('text/markdown')
      const type = markdown ? 'text/markdown' : (site.type ?? 'text/html')
      if (site.wait) await new Promise(done => setTimeout(done, site.wait))
      if (site.to) {
        response.writeHead(302, { location: site.to })
        return response.end()
      }
      response.writeHead(site.status ?? 200, { 'content-type': `${type}; charset=utf-8` })
      return response.end(markdown ? site.markdown : (site.html ?? ''))
    }
    if (request.url.startsWith('/files/')) {
      chat.fetched.push(request.url)
      if (request.headers.cookie) chat.rejected.push('a file request carried cookies')
      const type = request.url.endsWith('.mp4') ? 'video/mp4' : 'image/jpeg'
      if (request.url.includes('expired')) response.writeHead(403)
      else response.setHeader('content-type', type)
      return response.end(`bytes of ${request.url}`)
    }
    if (!request.headers.cookie?.includes('sessionid=s1')) chat.rejected.push('no session cookie')
    if (request.url === '/direct/inbox/') {
      chat.csrf = `csrf-${chat.requests}`
      response.setHeader('set-cookie', `csrftoken=${chat.csrf}; Path=/; Max-Age=31449600`)
      const define = [
        ['DTSGInitialData', [], { token: chat.token }, 258],
        ['LSD', [], { token: 'lsd-1' }, 323],
        ['IGDMqttWebDeviceID', [], { clientId: 'device-1' }, 3003],
        ['DGWWebConfig', [], { appId: '936619743392459' }, 4001],
        [
          'PolarisViewer',
          [],
          { id: SELF.id, data: { username: SELF.username, fbid: '900' } },
          7000,
        ],
        [
          'CurrentUserInitialData',
          [],
          { APP_ID: '936619743392459', USER_ID: '0', NAME: 'a "}" b' },
          270,
        ],
        [
          'SiteData',
          [],
          { __spin_r: 1, __spin_b: 'trunk', __spin_t: 2, hsi: '3', haste_session: '4' },
          317,
        ],
      ]
      return response.end(
        `<html><script type="application/json">${JSON.stringify({ define })}</script></html>`,
      )
    }
    const post = /^\/api\/v1\/media\/(\d+)\/info\/$/.exec(request.url)?.[1]
    if (post) {
      chat.fetched.push(request.url)
      if (!chat.posts[post]) response.writeHead(400)
      return response.end(JSON.stringify({ items: chat.posts[post] ? [chat.posts[post]] : [] }))
    }
    if (request.url.startsWith('/messenger_image/')) {
      const query = new URL(request.url, 'http://fake').searchParams
      if (query.get('fb_dtsg') !== chat.token) chat.rejected.push('an upload had no token')
      if (chat.refuseUploads) {
        response.writeHead(403)
        return response.end('no')
      }
      chat.uploads.push({ body, headers: request.headers })
      return response.end('{"media_id":17900000000000000123}')
    }
    const form = new URLSearchParams(body)
    if (form.get('fb_dtsg') !== chat.token) return json({ error: 1357004, errorSummary: 'reload' })
    if (request.headers['x-csrftoken'] !== chat.csrf) chat.rejected.push('stale csrf token')
    const variables = JSON.parse(form.get('variables'))
    if (form.get('fb_api_req_friendly_name') === 'IGDThreadDetailQuery') {
      chat.polls++
      const thread = {
        id: variables.thread_fbid,
        thread_id: `short-${variables.thread_fbid}`,
        thread_title: 'test chat',
        viewer: SELF,
        users: USERS,
        slide_messages: page(chat.messages.length),
      }
      return json({ data: { get_slide_thread_nullable: { as_ig_direct_thread: thread } } })
    }
    if (form.get('fb_api_req_friendly_name') === 'IGDMessageListOffMsysQuery') {
      const slide_messages = page(Number(variables.after))
      return json({ data: { fetch__SlideThread: { as_ig_direct_thread: { slide_messages } } } })
    }
    if (form.get('fb_api_req_friendly_name') === 'PolarisDirectInboxQuery') {
      const position = { iris_inactive_subscription_uq_seq_id: String(chat.live.position) }
      return json({ data: { get_slide_mailbox_for_iris_subscription: position } })
    }
    if (form.get('fb_api_req_friendly_name') === 'IGDirectReactionSendMutation') {
      const { message_id: id, emoji, thread_id: thread, reaction_status: status } = variables.input
      chat.reactions.push({ id, emoji, thread, status })
      const name = 'xig_direct_reaction_send_with_slide_messaging_response'
      return json({ data: { [name]: chat.refuseReactions ? null : { id, reactions: [] } } })
    }
    const photo = variables.attachment_fbid
    const text = photo ? '[photo]' : variables.text.sensitive_string_value
    chat.sends.push({
      text,
      photo,
      replyTo: variables.reply_to_message_id,
      sendId: variables.offline_threading_id,
      mentions: variables.mentions,
      mentionedIds: variables.mentioned_user_ids,
    })
    const image = { text_body: null, content: { __typename: 'SlideMessageImageContent' } }
    const quoted = { replied_to_message_id: variables.reply_to_message_id }
    const sent = chat.add('900', text, { ...quoted, ...(photo ? image : {}) })
    if (chat.loseNextResponse) {
      chat.loseNextResponse = false
      return request.socket.destroy()
    }
    json({
      data: {
        [`xig_direct_${photo ? 'media' : 'text'}_send_with_slide_messaging_response`]: {
          message_id: sent.message_id,
        },
      },
    })
  })
  chat.live = fakeLive(server.server, chat)
  return Object.assign(chat, server)
}

const said = call =>
  call.input
    .filter(step => step.type === 'user_input')
    .map(step => step.content[0].text)
    .join('\n\n')

export async function fakeGemini() {
  const gemini = {
    /** One entry per turn: the [name, arguments] calls to make before answering. */
    lookups: [],
    ids: 0,
    /** The web search behind the next answer: { queries, citations }. */
    web: null,
    /** Calls that read one page or file, and whether pages open. */
    reads: [],
    pagesOpen: true,
    /** Exchanges sent ahead of the questions, and what goes wrong with the next: 'failed' or 'lookup'. */
    primers: [],
    primer: null,
    /** What the model gets to read before it starts, and what each tool returned in the newest request. */
    first: () => said(gemini.calls.at(-1)),
    results: () =>
      gemini.calls
        .findLast(call => !said(call).includes(': (scheduled task'))
        .input.filter(step => step.type === 'function_result')
        .map(step => step.result[0].text),
    calls: [],
    failures: 0,
    /** Whether every scheduled task fails. */
    failTasks: false,
    /** The line that is sent before a hard question is answered. */
    quip: 'warming up',
    /** Requests for the note on how the group talks, and for lines of the summary tree. */
    voices: [],
    /** The requests to write a note about someone. */
    abouts: [],
    /** The requests to pick a reaction, and what it picks. */
    reactions: [],
    emoji: 'none',
    /** The requests to write the page of lasting facts. */
    pages: [],
    lines: [],
    /** Sent once per number, in place of an answer, with status 200. */
    nonsense: [],
    answer: 'ok',
    /** How long an answer takes, and a note for the memory. */
    delay: 0,
    learningDelay: 0,
    usage: { total_input_tokens: 100, total_output_tokens: 10 },
  }
  const server = await listen(async (_request, body, response) => {
    const quick = body.includes('the one short message you send first')
    if (gemini.delay && !quick) await new Promise(done => setTimeout(done, gemini.delay))
    const call = JSON.parse(body)
    const say = text => {
      const output = { type: 'model_output', content: [{ type: 'text', text }] }
      response.end(JSON.stringify({ steps: [output], usage: gemini.usage }))
    }
    if (call.system_instruction?.startsWith('You help')) {
      gemini.voices.push(call)
      return say('Lowercase, short, lots of lowk.')
    }
    const about = /Write a note to yourself about (.+?), so/.exec(call.system_instruction)?.[1]
    if (about) {
      gemini.abouts.push({ about, text: call.input[0].content[0].text })
      const { length } = gemini.abouts
      await new Promise(done => setTimeout(done, gemini.learningDelay))
      return say(`${about} note ${length}`)
    }
    if (call.system_instruction?.includes('the one short message you send first')) {
      return say(gemini.quip)
    }
    if (call.system_instruction?.includes('The emoji becomes your reaction')) {
      gemini.reactions.push(call)
      return say(gemini.emoji)
    }
    if (call.system_instruction?.includes('Keep one page of Markdown')) {
      gemini.pages.push(call.input[0].content[0].text)
      return say(`## Plans\n- page ${gemini.pages.length} (0/0)`)
    }
    if (call.system_instruction?.startsWith('You write the long-term memory')) {
      gemini.lines.push(call)
      return say(`line ${gemini.lines.length}`)
    }
    if (!call.tools?.some(tool => tool.type === 'function')) {
      gemini.reads.push(call)
      const text = `read ${gemini.reads.length}`
      const url = /https?:\S+/.exec(call.input[0].content[0].text)?.[0]
      const status = gemini.pagesOpen ? 'success' : 'error'
      const page = { type: 'url_context_result', result: [{ url, status }] }
      const output = { type: 'model_output', content: [{ type: 'text', text }] }
      const steps = call.tools ? [page, output] : [output]
      return response.end(JSON.stringify({ steps, usage: gemini.usage }))
    }
    if (call.input.length === 1 && said(call).endsWith('Reply only: ready')) {
      gemini.primers.push(call)
      if (gemini.primer === 'failed') {
        response.writeHead(503)
        return response.end('{}')
      }
      const ready =
        gemini.primer === 'lookup'
          ? { type: 'function_call', id: 'early', name: 'zoom', arguments: {} }
          : { type: 'model_output', content: [{ type: 'text', text: 'ready' }] }
      const thought = { type: 'thought', signature: `primer-${gemini.primers.length}` }
      return response.end(JSON.stringify({ steps: [thought, ready], usage: gemini.usage }))
    }
    gemini.calls.push(call)
    if (gemini.nonsense.length) return response.end(gemini.nonsense.shift())
    const task = said(call).includes(': (scheduled task')
    if (gemini.failures > 0 || (gemini.failTasks && task)) {
      if (!task) gemini.failures--
      response.writeHead(503)
      return response.end('{"error":{"code":"service_unavailable"}}')
    }
    const calls = gemini.lookups.shift()
    if (calls) {
      const steps = calls.map(([name, args]) => ({
        id: `call_${++gemini.ids}`,
        type: 'function_call',
        name,
        arguments: args,
      }))
      const thought = { signature: `signed-${gemini.ids}`, type: 'thought' }
      return response.end(JSON.stringify({ steps: [thought, ...steps], usage: gemini.usage }))
    }
    const web = gemini.web
    gemini.web = null
    const annotations = web?.citations.map(citation => ({ type: 'url_citation', ...citation }))
    const content = [{ type: 'text', text: gemini.answer, annotations }]
    const search = { type: 'google_search_call', arguments: { queries: web?.queries } }
    response.setHeader('content-type', 'application/json')
    response.end(
      JSON.stringify({
        steps: [{ type: 'thought' }, ...(web ? [search] : []), { type: 'model_output', content }],
        usage: gemini.usage,
      }),
    )
  })
  return Object.assign(gemini, server)
}

/**
 * A copy of the Worker's configuration in which the browser is a small fake Worker, because the
 * local one would download Chrome. It returns the page's HTML, marked as rendered.
 */
export function fakeBrowserConfig(folder, harness) {
  const original = readFileSync(join(harness, 'wrangler.toml'), 'utf8')
  const binding = '[browser]\nbinding = "BROWSER"'
  if (!original.includes(binding)) throw new Error('wrangler.toml has no browser binding')
  const main = join(folder, 'wrangler.toml')
  const browser = join(folder, 'browser.toml')
  const service = '[[services]]\nbinding = "BROWSER"\nservice = "browser"\nentrypoint = "Browser"'
  writeFileSync(
    main,
    original
      .replace(binding, service)
      .replace(/"\.\/(src\/index\.ts|public)"/g, (_, path) => JSON.stringify(join(harness, path)))
      .replace(/^"\$schema".*$/m, ''),
  )
  writeFileSync(
    browser,
    'name = "browser"\nmain = "browser.mjs"\ncompatibility_date = "2026-06-01"\n',
  )
  writeFileSync(
    join(folder, 'browser.mjs'),
    `import { WorkerEntrypoint } from 'cloudflare:workers'
export class Browser extends WorkerEntrypoint {
  async quickAction(action, { url, html: page }) {
    if (action === 'screenshot') {
      if (page.includes('crash')) return Response.json({ success: false }, { status: 422 })
      const header = new DataView(new ArrayBuffer(24))
      header.setUint32(16, page.includes('wide') ? 4000 : 1080)
      return new Response(new Blob([header, page]), { headers: { 'content-type': 'image/png' } })
    }
    const html = await (await fetch(url)).text()
    if (action !== 'markdown' || html.includes('crash')) {
      return Response.json({ success: false, errors: [{ message: 'failed' }] }, { status: 422 })
    }
    return Response.json({ success: true, result: html })
  }
}
export default { fetch: () => new Response(null, { status: 404 }) }
`,
  )
  return [main, browser]
}
