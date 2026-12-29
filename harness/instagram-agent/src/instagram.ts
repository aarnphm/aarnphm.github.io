/**
 * The four Instagram web calls the agent needs. Request shapes and document ids come from
 * mautrix-meta (AGPL-3.0, github.com/mautrix/meta at fcd011b, pkg/instameow and pkg/messagix).
 */

const DOCS = {
  thread: { id: '37117700834487428', name: 'IGDThreadDetailQuery' },
  page: { id: '27502152406082940', name: 'IGDMessageListOffMsysQuery' },
  send: { id: '26911679871773184', name: 'IGDirectTextSendMutation' },
}
const DEFAULT_APP_ID = '936619743392459'
const PLEASE_LOG_IN = 1357001
const PLEASE_RELOAD = 1357004
const RATE_LIMITED = 1675004
const COOKIE_NAMES = new Set(
  'sessionid csrftoken ds_user_id mid ig_did datr rur shbid shbts'.split(' '),
)
const USER_AGENT =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36'

/** Instagram wants a person: login, checkpoint, consent or suspension. Never retried. */
export class HaltError extends Error {}
export class RateLimitError extends Error {}
class StaleTokensError extends Error {}

export type ChatUser = { fbid: string; igid: string; username: string; fullName: string }
export type ChatMessage = {
  id: string
  ts: number
  sender: string
  kind: 'text' | 'media' | 'event'
  text: string
  replyTo: string | null
  replyToSender: string | null
  mentions: string[]
}
/** A tag inside a sent message. Offsets count UTF-16 units, as JavaScript strings do. */
export type Tag = { offset: number; length: number; fbid: string }
export type MessagePage = { messages: ChatMessage[]; older: string | null }
export type Thread = {
  id: string
  title: string
  viewer: ChatUser
  users: ChatUser[]
  page: MessagePage
}
type Tokens = {
  dtsg: string
  lsd: string
  appId: string
  userId: string
  jazoest: string
  cometReq: string
  connection: string
  webSession: string
  site: { rev: string; spinB: string; spinT: string; hsi: string; hs: string }
  loadedAt: number
}
/** Survives restarts: Instagram rotates cookies, so the stored copy outranks the secret. */
export type Session = { cookies: Record<string, string>; claim: string; tokens: Tokens | null }

type Json = Record<string, any>

export function parseCookies(header: string) {
  const pairs = header.split(';').map(part => {
    const at = part.indexOf('=')
    return [part.slice(0, at).trim(), part.slice(at + 1).trim()] as const
  })
  return Object.fromEntries(pairs.filter(([name, value]) => COOKIE_NAMES.has(name) && value))
}

/** Reads `["Name",[],{...},id]` out of the page's inline server JSON. */
function readDefinition(html: string, name: string): Json | null {
  const start = html.indexOf(`["${name}",[],{`)
  if (start < 0) return null
  const from = start + name.length + 7
  let depth = 0
  let quoted = false
  for (let i = from; i < html.length; i++) {
    const char = html[i]
    if (quoted) {
      if (char === '\\') i++
      else if (char === '"') quoted = false
    } else if (char === '"') quoted = true
    else if (char === '{') depth++
    else if (char === '}' && --depth === 0) return JSON.parse(html.slice(from, i + 1))
  }
  return null
}

function readTokens(html: string): Tokens {
  const dtsg = readDefinition(html, 'DTSGInitialData') ?? readDefinition(html, 'DTSGInitData')
  const lsd = readDefinition(html, 'LSD')
  const user = readDefinition(html, 'CurrentUserInitialData')
  const site = readDefinition(html, 'SiteData')
  const viewer = readDefinition(html, 'PolarisViewer')
  const page = /<title>([^<]*)/.exec(html)?.[1]?.trim() ?? 'no title'
  if (!dtsg?.token || !lsd?.token) throw new Error(`inbox page has no request tokens (${page})`)
  if (!viewer?.id) throw new HaltError(`the session is not logged in (${page})`)
  const ajax = new URLSearchParams(
    /<script[^>]*id="__eqmc"[^>]*>([^<]*)/
      .exec(html)?.[1]
      ?.split('?')[1]
      ?.split('"')[0]
      ?.replace(/\\u0026/g, '&'),
  )
  const label = () => Math.random().toString(36).slice(2, 8).padEnd(6, '0')
  const sum = [...String(dtsg.token)].reduce((total, char) => total + char.charCodeAt(0), 0)
  return {
    dtsg: dtsg.token,
    lsd: lsd.token,
    appId: String(user?.APP_ID ?? DEFAULT_APP_ID),
    userId: String(user?.USER_ID ?? '0'),
    jazoest: ajax.get('jazoest') ?? `2${sum}`,
    cometReq: ajax.get('__comet_req') ?? '7',
    connection: String(
      readDefinition(html, 'WebConnectionClassServerGuess')?.connectionClass ?? 'EXCELLENT',
    ),
    webSession: `${label()}:${label()}:${label()}`,
    site: {
      rev: String(site?.__spin_r ?? ''),
      spinB: String(site?.__spin_b ?? ''),
      spinT: String(site?.__spin_t ?? ''),
      hsi: String(site?.hsi ?? ''),
      hs: String(site?.haste_session ?? ''),
    },
    loadedAt: Date.now(),
  }
}

function toUser(raw: Json): ChatUser {
  return {
    fbid: String(raw.interop_messaging_user_fbid ?? ''),
    igid: String(raw.id ?? raw.pk ?? ''),
    username: String(raw.username ?? ''),
    fullName: String(raw.full_name ?? ''),
  }
}

function describe(raw: Json): Pick<ChatMessage, 'kind' | 'text'> {
  const content: Json = raw.content ?? {}
  const type = String(content.__typename ?? raw.content_type ?? '')
  if (/admin/i.test(type)) return { kind: 'event', text: String(raw.igd_snippet ?? '') }
  const text = raw.text_body || content.text_body
  if (text) return { kind: 'text', text: String(text) }
  const share: Json | undefined = content.xma
  if (share) {
    const parts = [share.xmaTitle || share.title_text, share.caption_body_text, share.target_url]
    return { kind: 'media', text: `[shared] ${parts.filter(Boolean).join(' | ')}` }
  }
  return { kind: 'media', text: `[${raw.igd_snippet || type || 'attachment'}]` }
}

function toMessage(raw: Json): ChatMessage {
  const quoted: Json | null = raw.replied_to_message ?? null
  return {
    id: String(raw.message_id ?? raw.id),
    ts: Number(raw.timestamp_ms),
    sender: String(raw.sender_fbid ?? ''),
    ...describe(raw),
    replyTo: raw.replied_to_message_id ?? quoted?.message_id ?? null,
    replyToSender: quoted?.sender_fbid ? String(quoted.sender_fbid) : null,
    mentions: (raw.mentions ?? []).map((mention: Json) => String(mention.user_fbid)),
  }
}

function toPage(raw: Json | undefined): MessagePage {
  const info: Json = raw?.page_info ?? {}
  return {
    messages: (raw?.edges ?? []).map((edge: Json) => toMessage(edge.node)),
    older: info.has_next_page ? (info.end_cursor ?? null) : null,
  }
}

function explain(parsed: Json) {
  const first: Json = parsed.errors?.find(Boolean) ?? {}
  const parts = [
    parsed.error ?? first.code,
    parsed.errorSummary ?? first.summary,
    parsed.errorDescription ?? first.description ?? first.message,
  ]
  const text = parts.filter(Boolean).join(' | ')
  return text || `empty data (${Object.keys(parsed.data ?? parsed).join(', ')})`
}

export class InstagramClient {
  private requests = 0

  constructor(
    private session: Session,
    private origin: string,
    private save: (session: Session) => void,
  ) {}

  async thread(fbid: string): Promise<Thread> {
    const data = await this.query(DOCS.thread, {
      min_uq_seq_id: null,
      thread_fbid: fbid,
      __relay_internal__pv__IGDEnableOffMsysChatThemesQErelayprovider: false,
      __relay_internal__pv__IGDInitialMessagePageCountrelayprovider: 20,
      __relay_internal__pv__PolarisAIGMAccountLabelEnabledrelayprovider: false,
    })
    const raw = data.get_slide_thread_nullable?.as_ig_direct_thread
    if (!raw?.viewer) throw new Error('thread is not visible to this account')
    return {
      id: String(raw.id),
      title: String(raw.thread_title ?? ''),
      viewer: toUser(raw.viewer),
      users: (raw.users ?? []).map(toUser),
      page: toPage(raw.slide_messages),
    }
  }

  async olderMessages(threadId: string, cursor: string): Promise<MessagePage> {
    const data = await this.query(DOCS.page, {
      after: cursor,
      before: null,
      first: 20,
      last: null,
      newer_than_message_id: null,
      older_than_message_id: null,
      id: threadId,
      __relay_internal__pv__IGDInitialMessagePageCountrelayprovider: 20,
    })
    return toPage(data.fetch__SlideThread?.as_ig_direct_thread?.slide_messages)
  }

  async send(
    threadId: string,
    message: { text: string; replyTo: string | null; sendId: string; tags: Tag[] },
  ) {
    const { text, replyTo, sendId, tags } = message
    const data = await this.query(DOCS.send, {
      ig_thread_igid: threadId,
      offline_threading_id: sendId,
      recipient_igids: null,
      replied_to_client_context: null,
      replied_to_item_id: null,
      reply_to_message_id: replyTo,
      sampled: null,
      text: { sensitive_string_value: text },
      mentions: tags.length ? tags : null,
      mentioned_user_ids: tags.length ? [...new Set(tags.map(tag => tag.fbid))] : null,
      commands: null,
      forwarded_from_thread_id: null,
      is_forwarded_from_own_message: null,
      send_attribution: 'igd_web_chat_tab:in_thread',
    })
    const sent = data.xig_direct_text_send_with_slide_messaging_response
    if (!sent) throw new Error('send returned no message')
    return String(sent.message_id ?? sent.id ?? '')
  }

  private async query(
    doc: { id: string; name: string },
    variables: Json,
    retried = false,
  ): Promise<Json> {
    const tokens = this.session.tokens ?? (await this.loadTokens())
    try {
      return await this.graphql(doc, variables, tokens)
    } catch (error) {
      if (!(error instanceof StaleTokensError) || retried) throw error
      this.session.tokens = null
      return this.query(doc, variables, true)
    }
  }

  private async loadTokens() {
    const response = await this.request('/direct/inbox/', {
      headers: {
        accept: 'text/html',
        'sec-fetch-dest': 'document',
        'sec-fetch-mode': 'navigate',
        'sec-fetch-site': 'none',
      },
    })
    this.session.tokens = readTokens(await response.text())
    this.save(this.session)
    return this.session.tokens
  }

  private async graphql(doc: { id: string; name: string }, variables: Json, tokens: Tokens) {
    const response = await this.request('/api/graphql', {
      method: 'POST',
      headers: {
        accept: '*/*',
        'content-type': 'application/x-www-form-urlencoded',
        origin: this.origin,
        referer: `${this.origin}/direct/inbox/`,
        'sec-fetch-dest': 'empty',
        'sec-fetch-mode': 'cors',
        'sec-fetch-site': 'same-origin',
        'x-asbd-id': '359341',
        'x-fb-friendly-name': doc.name,
        'x-fb-lsd': tokens.lsd,
        'x-ig-app-id': tokens.appId,
        'x-csrftoken': this.session.cookies.csrftoken ?? '',
        ...(this.session.claim ? { 'x-ig-www-claim': this.session.claim } : {}),
      },
      body: new URLSearchParams({
        __d: 'www',
        __user: tokens.userId,
        __a: '1',
        __req: (++this.requests).toString(36),
        __hs: tokens.site.hs,
        __ccg: tokens.connection,
        __rev: tokens.site.rev,
        __s: tokens.webSession,
        __comet_req: tokens.cometReq,
        __jssesw: '1',
        __hsi: tokens.site.hsi,
        fb_dtsg: tokens.dtsg,
        jazoest: tokens.jazoest,
        lsd: tokens.lsd,
        __spin_r: tokens.site.rev,
        __spin_b: tokens.site.spinB,
        __spin_t: tokens.site.spinT,
        fb_api_caller_class: 'RelayModern',
        fb_api_req_friendly_name: doc.name,
        variables: JSON.stringify(variables),
        server_timestamps: 'true',
        doc_id: doc.id,
      }),
    })
    const body = (await response.text()).replace(/^for \(;;\);/, '')
    let parsed: Json
    try {
      parsed = JSON.parse(body)
    } catch {
      throw new Error(`${doc.name} returned something other than JSON`)
    }
    const codes = [parsed.error, ...(parsed.errors ?? []).map((error: Json) => error?.code)]
    if (codes.includes(PLEASE_LOG_IN)) throw new HaltError(`${doc.name}: please log in`)
    if (codes.includes(PLEASE_RELOAD)) throw new StaleTokensError()
    if (codes.includes(RATE_LIMITED)) throw new RateLimitError(doc.name)
    if (/^(login|challenge|checkpoint|consent)_required$/.test(parsed.message ?? '')) {
      throw new HaltError(parsed.message)
    }
    const data: Json | undefined = parsed.data
    if (!data || !Object.values(data).some(Boolean)) {
      throw new Error(`${doc.name} failed: ${explain(parsed)}`)
    }
    return data
  }

  private async request(path: string, init: RequestInit) {
    const cookie = Object.entries(this.session.cookies)
      .map(([name, value]) => `${name}=${value}`)
      .join('; ')
    const response = await fetch(this.origin + path, {
      ...init,
      redirect: 'manual',
      signal: AbortSignal.timeout(30_000),
      headers: {
        ...(init.headers as Record<string, string>),
        'accept-language': 'en-US,en;q=0.9',
        'user-agent': USER_AGENT,
        cookie,
      },
    })
    if (response.status >= 300 && response.status < 400) {
      const target = new URL(response.headers.get('location') ?? '/', this.origin)
      throw new HaltError(`redirected to ${target.pathname}`)
    }
    this.keepCookies(response)
    if (response.status === 429) throw new RateLimitError(path)
    if (response.status === 401 || response.status === 403) {
      throw new HaltError(`HTTP ${response.status} on ${path}`)
    }
    if (!response.ok) throw new Error(`HTTP ${response.status} on ${path}`)
    return response
  }

  private keepCookies(response: Response) {
    for (const header of response.headers.getSetCookie()) {
      const [pair = '', ...attributes] = header.split(';')
      const at = pair.indexOf('=')
      const name = pair.slice(0, at).trim()
      const value = pair.slice(at + 1).trim()
      if (!COOKIE_NAMES.has(name)) continue
      const expired = attributes.some(attribute => /^\s*max-age=(0|-\d+)\s*$/i.test(attribute))
      if (expired && name === 'sessionid') throw new HaltError('Instagram ended the session')
      if (expired) delete this.session.cookies[name]
      else this.session.cookies[name] = value
    }
    this.session.claim = response.headers.get('x-ig-set-www-claim') ?? this.session.claim
    this.save(this.session)
  }
}
