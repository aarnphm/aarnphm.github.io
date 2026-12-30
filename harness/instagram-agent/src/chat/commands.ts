import type { ChatMessage, ChatUser, Tag } from '../instagram/data'

export type Command =
  | { kind: 'ask'; text: string }
  | { kind: 'set-prompt'; prompt: string }
  | { kind: 'show-prompt' }
  | { kind: 'reset-prompt' }
  | { kind: 'show-help' }
  | { kind: 'show-usage' }
  | { kind: 'show-memory' }
  | { kind: 'show-tasks' }
  | { kind: 'show-persona' }
  | { kind: 'set-persona'; name: string }

/** What the bot goes by unless its owner switched it to another personality. */
export const DEFAULT_NAME = 'Bob'

/**
 * Its username is what Instagram can tag. Saying one of its names also calls it, and picks the
 * personality that answers. `name` is the one that answers when nobody said which.
 */
export type Self = { fbid: string; username: string; name: string; names: string[] }

const escaped = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
const handlePattern = (username: string) => new RegExp(`@${escaped(username)}(?!\\w)`, 'gi')
/** "@bob" calls the bot like a tag, unless it is the start of someone's username. */
const atName = (name: string) => `@${escaped(name)}(?![\\p{L}\\p{N}_]|\\.\\w)`
const namePattern = (name: string) =>
  new RegExp(`(?<![\\p{L}\\p{N}@._])(?:${atName(name)}|${escaped(name)}(?![\\p{L}\\p{N}_]))`, 'iu')

/** Whether text contains the bot's `@username`, or `@` and one of its names, as a whole word. */
export function mentions(text: string, self: Self) {
  if (handlePattern(self.username).test(text)) return true
  return self.names.some(name => new RegExp(`(?<![\\p{L}\\p{N}])${atName(name)}`, 'iu').test(text))
}

/** The first of the bot's names that text says. */
export function nameIn(text: string, { names }: Self) {
  const said = names.map(name => ({ name, at: text.search(namePattern(name)) }))
  return said.filter(({ at }) => at >= 0).toSorted((a, b) => a.at - b.at)[0]?.name
}

/** Who should answer: the name in the message, else the nearest one that people said in its thread. */
export function called(text: string, thread: Quoted[], self: Self) {
  const others = thread.filter(({ sender }) => sender !== self.fbid)
  for (const said of [text, ...others.map(quoted => quoted.text)]) {
    const name = nameIn(said, self)
    if (name) return { ...self, name }
  }
  return self
}

type Quoted = { sender: string; text: string }

/**
 * A message addresses the bot by a tag, by its name, or by being in a thread where either came up or
 * where the bot wrote. `thread` is what it replies to, nearest first.
 */
export function isAddressed(message: ChatMessage, self: Self, thread: Quoted[]) {
  if (message.sender === self.fbid || message.kind !== 'text') return false
  const calls = (text: string) => mentions(text, self) || !!nameIn(text, self)
  const own = message.replyToSender ?? thread[0]?.sender
  if (message.mentions.includes(self.fbid) || own === self.fbid || calls(message.text)) return true
  // People also laugh at each other in a thread. Only words need an answer.
  const hasWords = /[\p{L}\p{N}?]/u.test(message.text)
  return hasWords && thread.some(({ sender, text }) => sender === self.fbid || calls(text))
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
export const helpText = ({
  username,
  name,
}: Self) => `I'm ${name}. Say my name, tag me or reply to me, and ask in your own words. I can:
- catch you up, or find who said what and when
- open links, photos, videos and reels posted here
- search the web, and draw formulas
- call you by a nickname ("call me J")
- keep a note ("remember that..."), or forget one
- do things later ("remind us Friday at 5", "every Monday...")
- think harder, if you write ultrathink

Try "@${username} what did I miss since yesterday?"

Commands, after @${username}:
- help? shows this
- memory? shows what I remember
- tasks? shows what is scheduled
- usage? shows today's spend
- system: <text> sets how I act for everyone
- system? shows that, and reset clears it

I read the whole chat, including my own answers.`

/** "Bob, usage?" works like "@bot usage?". */
export function parseCommand(text: string, self: Self): Command {
  const names = self.names.map(escaped).join('|')
  const body = text
    .replace(handlePattern(self.username), ' ')
    .replace(/[ \t]+/g, ' ')
    .trim()
    .replace(new RegExp(`^@?(?:${names})\\s*[,:]?\\s+`, 'i'), '')
    .trim()
  const prompt = /^system\s*:\s*([\s\S]+)$/i.exec(body)?.[1]?.trim()
  if (prompt) return { kind: 'set-prompt', prompt }
  if (/^system\s*[?:]?$/i.test(body)) return { kind: 'show-prompt' }
  if (/^help\s*[?!.]?$/i.test(body)) return { kind: 'show-help' }
  if (/^usage\s*\??$/i.test(body)) return { kind: 'show-usage' }
  if (/^memor(y|ies)\s*\??$/i.test(body)) return { kind: 'show-memory' }
  const persona = /^persona\s*:\s*(.+)$/i.exec(body)?.[1]?.trim()
  if (persona) return { kind: 'set-persona', name: persona }
  if (/^persona\s*\?$/i.test(body)) return { kind: 'show-persona' }
  if (/^tasks\s*\??$/i.test(body)) return { kind: 'show-tasks' }
  if (/^reset[.!]?$/i.test(body)) return { kind: 'reset-prompt' }
  return { kind: 'ask', text: body }
}
