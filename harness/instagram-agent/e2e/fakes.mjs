import { createServer } from 'node:http'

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
      resolve({ origin: `http://127.0.0.1:${server.address().port}`, close: () => server.close() }),
    )
  })
}

/** Serves the inbox page and the three GraphQL documents, and rejects stale tokens or cookies. */
export async function fakeInstagram() {
  const chat = {
    messages: [],
    sends: [],
    requests: 0,
    rejected: [],
    token: 'dtsg-1',
    csrf: 'csrf-0',
    loseNextResponse: false,
    checkpoint: false,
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
  const server = await listen((request, body, response) => {
    chat.requests++
    const json = value => response.end(`for (;;);${JSON.stringify(value)}`)
    if (chat.checkpoint) {
      response.writeHead(302, { location: '/challenge/action/' })
      return response.end()
    }
    if (!request.headers.cookie?.includes('sessionid=s1')) chat.rejected.push('no session cookie')
    if (request.url === '/direct/inbox/') {
      chat.csrf = `csrf-${chat.requests}`
      response.setHeader('set-cookie', `csrftoken=${chat.csrf}; Path=/; Max-Age=31449600`)
      const define = [
        ['DTSGInitialData', [], { token: chat.token }, 258],
        ['LSD', [], { token: 'lsd-1' }, 323],
        ['PolarisViewer', [], { id: SELF.id, data: { username: SELF.username } }, 7000],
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
    const form = new URLSearchParams(body)
    if (form.get('fb_dtsg') !== chat.token) return json({ error: 1357004, errorSummary: 'reload' })
    if (request.headers['x-csrftoken'] !== chat.csrf) chat.rejected.push('stale csrf token')
    const variables = JSON.parse(form.get('variables'))
    if (form.get('fb_api_req_friendly_name') === 'IGDThreadDetailQuery') {
      const thread = {
        id: variables.thread_fbid,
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
    const text = variables.text.sensitive_string_value
    chat.sends.push({
      text,
      replyTo: variables.reply_to_message_id,
      sendId: variables.offline_threading_id,
      mentions: variables.mentions,
      mentionedIds: variables.mentioned_user_ids,
    })
    const sent = chat.add('900', text)
    if (chat.loseNextResponse) {
      chat.loseNextResponse = false
      return request.socket.destroy()
    }
    json({
      data: { xig_direct_text_send_with_slide_messaging_response: { message_id: sent.message_id } },
    })
  })
  return Object.assign(chat, server)
}

export async function fakeGemini() {
  const gemini = {
    /** One entry per turn: the [name, arguments] calls to make before answering. */
    lookups: [],
    ids: 0,
    /** The first message the model gets, and what each tool returned in the newest request. */
    first: () => gemini.calls.at(-1).input[0].content[0].text,
    results: () =>
      gemini.calls
        .at(-1)
        .input.filter(step => step.type === 'function_result')
        .map(step => step.result[0].text),
    calls: [],
    failures: 0,
    answer: 'ok',
    usage: { total_input_tokens: 100, total_output_tokens: 10 },
  }
  const server = await listen((_request, body, response) => {
    gemini.calls.push(JSON.parse(body))
    if (gemini.failures > 0) {
      gemini.failures--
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
    const content = [{ type: 'text', text: gemini.answer }]
    response.setHeader('content-type', 'application/json')
    response.end(
      JSON.stringify({
        steps: [{ type: 'thought' }, { type: 'model_output', content }],
        usage: gemini.usage,
      }),
    )
  })
  return Object.assign(gemini, server)
}
