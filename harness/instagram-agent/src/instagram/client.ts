/**
 * The Instagram web calls the agent needs. Request shapes and document ids come from
 * mautrix-meta (AGPL-3.0, github.com/mautrix/meta at fcd011b, pkg/instameow and pkg/messagix).
 */

import { timedFetch } from '../http'
import {
  type Json,
  type MessagePage,
  pick,
  postId,
  type Tag,
  type Thread,
  toPage,
  toUser,
} from './data'

const DOCS = {
  thread: { id: '37117700834487428', name: 'IGDThreadDetailQuery' },
  page: { id: '27502152406082940', name: 'IGDMessageListOffMsysQuery' },
  send: { id: '26911679871773184', name: 'IGDirectTextSendMutation' },
  sendPhoto: { id: '25766288509716264', name: 'IGDirectMediaSendMutation' },
  react: { id: '24374451552236906', name: 'IGDirectReactionSendMutation' },
  inbox: { id: '27262915580045003', name: 'PolarisDirectInboxQuery' },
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
/** Instagram answered, and said no. */
export class RejectedError extends Error {}
export class RateLimitError extends Error {}
class StaleTokensError extends Error {}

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
  /** What the live connection needs to say who it is. */
  live: { deviceId: string; appId: string; viewerId: string; viewerFbid: string }
  loadedAt: number
}
/** Survives restarts: Instagram rotates cookies, so the stored copy outranks the secret. */
export type Session = { cookies: Record<string, string>; claim: string; tokens: Tokens | null }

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
    live: {
      deviceId: String(readDefinition(html, 'IGDMqttWebDeviceID')?.clientId ?? crypto.randomUUID()),
      appId: String(readDefinition(html, 'DGWWebConfig')?.appId ?? DEFAULT_APP_ID),
      viewerId: String(viewer.id),
      viewerFbid: String(viewer.data?.fbid ?? viewer.id),
    },
    loadedAt: Date.now(),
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
      shortId: String(raw.thread_id ?? ''),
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

  /** The files and caption of a post or reel. */
  async post(code: string) {
    const tokens = this.session.tokens ?? (await this.loadTokens())
    const response = await this.request(`/api/v1/media/${postId(code)}/info/`, {
      headers: {
        accept: '*/*',
        referer: `${this.origin}/p/${code}/`,
        'sec-fetch-dest': 'empty',
        'sec-fetch-mode': 'cors',
        'sec-fetch-site': 'same-origin',
        'x-asbd-id': '359341',
        'x-csrftoken': this.session.cookies.csrftoken ?? '',
        'x-ig-app-id': tokens.appId,
        'x-ig-www-claim': this.session.claim || '0',
        'x-requested-with': 'XMLHttpRequest',
      },
    })
    const item: Json = (JSON.parse(response) as Json).items?.[0] ?? {}
    const files = [item, ...(item.carousel_media ?? [])]
      .map(
        (part: Json) =>
          pick(part.video_versions, 480) ?? pick(part.image_versions2?.candidates, 720),
      )
      .filter(Boolean)
      .map(String)
    // A carousel repeats its first slide as the cover.
    return { files: [...new Set(files)], caption: String(item.caption?.text ?? '') }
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

  /** Uploads a PNG without posting it, and returns its id. A refusal never halts the bot. */
  async upload(png: Uint8Array, name: string) {
    const tokens = this.session.tokens ?? (await this.loadTokens())
    const own = this.origin === 'https://www.instagram.com'
    const host = own ? 'https://rupload.instagram.com' : this.origin
    const query = new URLSearchParams(this.webFields(tokens))
    const headers = {
      accept: '*/*',
      'accept-language': 'en-US,en;q=0.9',
      'content-type': 'application/octet-stream',
      cookie: this.cookieHeader(),
      'ig-u-ds-user-id': this.session.cookies.ds_user_id ?? '',
      image_type: 'FILE_ATTACHMENT',
      offset: '0',
      origin: this.origin,
      referer: `${this.origin}/`,
      'sec-fetch-dest': 'empty',
      'sec-fetch-mode': 'cors',
      'sec-fetch-site': 'same-site',
      'user-agent': USER_AGENT,
      'x-entity-length': String(png.length),
      'x-entity-name': `${name}.png`,
      'x-entity-type': 'image/png',
      'x-ig-d': 'www',
    }
    const url = `${host}/messenger_image/${crypto.randomUUID()}?${query}`
    const init = {
      method: 'POST',
      headers,
      body: new Blob([png as BlobPart]),
      redirect: 'manual' as const,
    }
    const answer = await timedFetch<string>(url, init, 30_000, async response => {
      return `${response.status} ${await response.text()}`
    }).catch(String)
    // The id is too long for a JSON number, so its digits are read from the text.
    const id = /^200 [\s\S]*"media_id"\s*:\s*"?(\d+)/.exec(answer)?.[1]
    if (!id) throw new RejectedError(`photo upload: ${answer.slice(0, 200)}`)
    return id
  }

  async sendPhoto(
    threadId: string,
    { photo, replyTo, sendId }: { photo: string; replyTo: string | null; sendId: string },
  ) {
    await this.query(DOCS.sendPhoto, {
      attachment_fbid: photo,
      thread_id: threadId,
      offline_threading_id: sendId,
      reply_to_message_id: replyTo,
      forwarded_from_thread_id: null,
      is_forwarded_from_own_message: null,
    })
  }

  async react(threadId: string, messageId: string, emoji: string) {
    const input = { emoji, item_id: '', message_id: messageId, thread_id: threadId }
    await this.query(DOCS.react, { input: { ...input, reaction_status: 'created' } })
  }

  async liveIds() {
    // A session saved by an older version has none yet.
    return this.session.tokens?.live ?? (await this.loadTokens()).live
  }

  /** Where the inbox is in its list of changes, so that the live connection starts there. */
  async inboxPosition() {
    const { deviceId } = await this.liveIds()
    const pv = '__relay_internal__pv__'
    const data = await this.query(DOCS.inbox, {
      device_id_for_iris_subscription: deviceId,
      [`${pv}IGDIsProfessionalAccountGKrelayprovider`]: false,
      [`${pv}IGDPinnedThreadsRenderEnabledGKrelayprovider`]: true,
      [`${pv}IGDMaxUnreadMessagesCountrelayprovider`]: 5,
      [`${pv}PolarisAIGMAccountLabelEnabledrelayprovider`]: false,
      [`${pv}IGDThreadListActionsEnabledGKrelayprovider`]: true,
    })
    const found = /"iris_inactive_subscription_uq_seq_id":"?(\d+)/.exec(JSON.stringify(data))?.[1]
    if (!found) throw new Error('the inbox has no position')
    return Number(found)
  }

  /** Opens one of the live sockets. A refusal never halts the bot, because polling still works. */
  async socket(path: 'lightspeed' | 'mqttbypass') {
    const { deviceId, appId, viewerId, viewerFbid } = await this.liveIds()
    const own = this.origin === 'https://www.instagram.com'
    const host = own ? 'https://gateway.instagram.com' : this.origin
    const query = new URLSearchParams({
      'x-dgw-appid': appId,
      'x-dgw-appversion': '0',
      'x-dgw-authtype': '6:0',
      'x-dgw-version': '5',
      'x-dgw-uuid': path === 'lightspeed' ? viewerFbid : viewerId,
      'x-dgw-tier': 'prod',
      ...(path === 'mqttbypass' ? { 'x-dgw-loggingid': crypto.randomUUID() } : {}),
      'x-dgw-deviceid': deviceId,
    })
    const response = await fetch(`${host}/ws/${path}?${query}`, {
      headers: {
        upgrade: 'websocket',
        cookie: this.cookieHeader(),
        origin: this.origin,
        'sec-fetch-dest': 'empty',
        'sec-fetch-mode': 'websocket',
        'sec-fetch-site': 'same-site',
        'user-agent': USER_AGENT,
      },
    })
    if (!response.webSocket) throw new Error(`${path}: HTTP ${response.status}`)
    return response.webSocket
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
    const page = await this.request('/direct/inbox/', {
      headers: {
        accept: 'text/html',
        'sec-fetch-dest': 'document',
        'sec-fetch-mode': 'navigate',
        'sec-fetch-site': 'none',
      },
    })
    this.session.tokens = readTokens(page)
    this.save(this.session)
    return this.session.tokens
  }

  /** Fields the web client adds to every request. */
  private webFields(tokens: Tokens) {
    return {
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
    }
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
        ...this.webFields(tokens),
        fb_api_caller_class: 'RelayModern',
        fb_api_req_friendly_name: doc.name,
        variables: JSON.stringify(variables),
        server_timestamps: 'true',
        doc_id: doc.id,
      }),
    })
    const body = response.replace(/^for \(;;\);/, '')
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
      throw new RejectedError(`${doc.name} failed: ${explain(parsed)}`)
    }
    return data
  }

  private async request(path: string, init: RequestInit) {
    const headers = {
      ...(init.headers as Record<string, string>),
      'accept-language': 'en-US,en;q=0.9',
      'user-agent': USER_AGENT,
      cookie: this.cookieHeader(),
    }
    const request = { ...init, redirect: 'manual' as const, headers }
    return timedFetch(this.origin + path, request, 30_000, async response => {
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
      return response.text()
    })
  }

  private cookieHeader() {
    return Object.entries(this.session.cookies)
      .map(([name, value]) => `${name}=${value}`)
      .join('; ')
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
