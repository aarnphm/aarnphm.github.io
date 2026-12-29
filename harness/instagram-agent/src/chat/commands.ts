import type { ChatMessage, ChatUser, Tag } from '../instagram/data'

export type Command =
  | { kind: 'ask'; text: string }
  | { kind: 'set-prompt'; prompt: string }
  | { kind: 'show-prompt' }
  | { kind: 'reset-prompt' }
  | { kind: 'show-help' }
  | { kind: 'show-usage' }
  | { kind: 'show-memory' }

export type Self = { fbid: string; username: string }

function handlePattern(username: string) {
  const escaped = username.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return new RegExp(`@${escaped}(?!\\w)`, 'gi')
}

/** Whether text contains the bot's `@username` as a whole word. */
export function mentions(text: string, username: string) {
  return handlePattern(username).test(text)
}

/** A message addresses the bot by @mention or by replying to one of its messages. */
export function isAddressed(message: ChatMessage, self: Self) {
  if (message.sender === self.fbid || message.kind !== 'text') return false
  return (
    message.mentions.includes(self.fbid) ||
    message.replyToSender === self.fbid ||
    mentions(message.text, self.username)
  )
}

/** Turns `@username` into a tag that notifies, for people who are in the chat right now. */
export function findTags(text: string, members: ChatUser[]): Tag[] {
  const byName = new Map(members.map(member => [member.username.toLowerCase(), member.fbid]))
  return [...text.matchAll(/(?<![\w./])@([\w.]+)/g)].flatMap(match => {
    let name = match[1]!.toLowerCase()
    // Usernames may end in a dot, but so do sentences.
    while (!byName.has(name) && name.endsWith('.')) name = name.slice(0, -1)
    const fbid = byName.get(name)
    return fbid ? [{ offset: match.index, length: name.length + 1, fbid }] : []
  })
}

/** The reply to "help?". It has to fit in one message. */
export const helpText = (
  username: string,
) => `Mention me or reply to one of my messages, and ask in your own words. I can:
- catch you up, or find who said what and when
- open links, photos, videos and reels posted here
- search the web, and draw formulas
- call you by a nickname ("call me J")
- keep a note ("remember that..."), or forget one

Try "@${username} what did I miss since yesterday?"

Commands, after @${username}:
- help? shows this
- memory? shows what I remember
- usage? shows today's spend
- system: <text> sets how I act for everyone
- system? shows that, and reset clears it

I read the whole chat, but not messages to me or my own answers. To follow up, reply to my message.`

export function parseCommand(text: string, username: string): Command {
  const body = text
    .replace(handlePattern(username), ' ')
    .replace(/[ \t]+/g, ' ')
    .trim()
  const prompt = /^system\s*:\s*([\s\S]+)$/i.exec(body)?.[1]?.trim()
  if (prompt) return { kind: 'set-prompt', prompt }
  if (/^system\s*[?:]?$/i.test(body)) return { kind: 'show-prompt' }
  if (/^help\s*[?!.]?$/i.test(body)) return { kind: 'show-help' }
  if (/^usage\s*\??$/i.test(body)) return { kind: 'show-usage' }
  if (/^memor(y|ies)\s*\??$/i.test(body)) return { kind: 'show-memory' }
  if (/^reset[.!]?$/i.test(body)) return { kind: 'reset-prompt' }
  return { kind: 'ask', text: body }
}
