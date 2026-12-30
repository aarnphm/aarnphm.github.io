/** What the bot keeps of Instagram's data, and how to read it out of the responses. */
export type Json = Record<string, any>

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
  /** Links to attached photos and videos. Instagram's links stop working after a while. */
  files: string[]
}
/** A tag inside a sent message. Offsets count UTF-16 units, as JavaScript strings do. */
export type Tag = { offset: number; length: number; fbid: string }
export type MessagePage = { messages: ChatMessage[]; older: string | null }
export type Thread = {
  id: string
  /** The id that the typing dots use. */
  shortId: string
  title: string
  viewer: ChatUser
  users: ChatUser[]
  page: MessagePage
}

export function toUser(raw: Json): ChatUser {
  return {
    fbid: String(raw.interop_messaging_user_fbid ?? ''),
    igid: String(raw.id ?? raw.pk ?? ''),
    username: String(raw.username ?? ''),
    fullName: String(raw.full_name ?? ''),
  }
}

const LABELS: [RegExp, string][] = [
  // Disappearing photos and videos are never opened, only named.
  [/Raven/, 'disappearing photo or video'],
  [/Image/, 'photo'],
  [/Video/, 'video'],
  [/MultiMedia/, 'photos'],
  [/Audio/, 'voice message'],
  [/Animated/, 'gif'],
  [/Music/, 'song'],
  [/Sticker/, 'sticker'],
  [/GenAI/, 'Meta AI answer'],
]

function describe(raw: Json): Pick<ChatMessage, 'kind' | 'text' | 'files'> {
  const content: Json = raw.content ?? {}
  const type = String(content.__typename ?? raw.content_type ?? '')
  if (/admin/i.test(type)) return { kind: 'event', text: String(raw.igd_snippet ?? ''), files: [] }
  const text = raw.text_body || content.text_body
  if (text) return { kind: 'text', text: String(text), files: [] }
  const share: Json | undefined = content.xma
  if (share) {
    const parts = [share.xmaTitle || share.title_text, share.caption_body_text, share.target_url]
    return { kind: 'media', text: `[shared] ${parts.filter(Boolean).join(' | ')}`, files: [] }
  }
  const label = LABELS.find(([pattern]) => pattern.test(type))?.[1]
  const lists = [content.attachments, content.videos, content.ordered_photo_video_attachments]
  const files = lists
    .flatMap(list => (Array.isArray(list) ? list : []))
    .map((file: Json) => file?.attachment_cdn_url || file?.preview_cdn_url)
    .filter(Boolean)
    .map(String)
  return { kind: 'media', text: `[${label ?? (raw.igd_snippet || type || 'attachment')}]`, files }
}

/** The short code in a link to a post or reel. Stories have none, and are not opened. */
export function postCode(text: string) {
  const link = /instagram\.com\/(?:[\w.]+\/)?(?:p|reels?|tv)\/([\w-]+)/.exec(text)
  return link?.[1] ?? null
}

/** Short codes are the post's number in base 64. Private posts add a suffix after 11 characters. */
export function postId(code: string) {
  const digits = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_'
  const add = (id: bigint, char: string) => id * 64n + BigInt(digits.indexOf(char))
  return code.slice(0, 11).split('').reduce(add, 0n).toString()
}

/** The smallest version that still shows detail, since the model does not need more. */
export function pick(versions: Json[] | undefined, enough: number) {
  const sorted = (versions ?? []).filter(v => v.url).toSorted((a, b) => a.width - b.width)
  return (sorted.find(version => version.width >= enough) ?? sorted.at(-1))?.url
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

export function toPage(raw: Json | undefined): MessagePage {
  const info: Json = raw?.page_info ?? {}
  return {
    messages: (raw?.edges ?? []).map((edge: Json) => toMessage(edge.node)),
    older: info.has_next_page ? (info.end_cursor ?? null) : null,
  }
}
