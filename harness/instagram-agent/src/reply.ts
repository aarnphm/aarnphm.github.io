import type { ChatLog } from './chat-log'
import { toCsv } from './csv'

const RECENT = 40
/** Instagram caps a message at 1,000 characters. */
export const MAX_PART = 950
const MAX_PARTS = 4

export function clock(timeZone: string) {
  const format = new Intl.DateTimeFormat('sv-SE', {
    timeZone,
    dateStyle: 'short',
    timeStyle: 'short',
  })
  return (ts: number) => format.format(ts)
}

/** Where the model starts: small CSV tables, then the request. It looks up the rest itself. */
export function buildInput(options: {
  log: ChatLog
  members: Set<string>
  self: { fbid: string; username: string }
  asker: string
  request: string
  quoted: { sender: string; text: string; media: number | null } | undefined
  memories: string
  /** The summary of the whole chat. First, because it changes least and the start is cached. */
  chat: string
  at: (ts: number) => string
}) {
  const { log, members, self, asker, request, quoted, memories, chat, at } = options
  const facts = [
    ['now', at(Date.now())],
    ['weekday', new Date(`${at(Date.now()).slice(0, 10)}T12:00Z`).toUTCString().slice(0, 3)],
    ['your_name', log.name(self.fbid)],
    ['your_username', self.username],
    ['asker', log.name(asker)],
    ...log.facts(asker),
    ...(quoted
      ? [
          ['asker_replies_to', log.name(quoted.sender)],
          ['message_replied_to', quoted.text],
          ['id_for_view_media', quoted.media],
        ]
      : []),
  ]
  const others = new Set([...members].filter(fbid => fbid !== self.fbid))
  return [
    ...(chat ? [`chat.csv (everything before the newest messages)\n${chat}`] : []),
    `facts.csv\n${toCsv(['field', 'value'], facts)}`,
    `people.csv\n${log.peopleCsv(others)}`,
    `memories.csv\n${memories}`,
    `days.csv\n${log.daysCsv()}`,
    `recent.csv (the newest messages only)\n${log.recentCsv(RECENT)}`,
    `${log.name(asker)} to @${self.username}: ${request || '(only mentioned you)'}`,
  ].join('\n\n')
}

/** Instagram shows Markdown literally, and long answers need more than one message. */
export function toParts(answer: string) {
  let rest = answer
    .replace(/\*\*(.+?)\*\*/g, '$1')
    .replace(/^#{1,6} +/gm, '')
    .replace(/^([ \t]*)[*-] +/gm, '$1• ')
    .replace(/`([^`\n]+)`/g, '$1')
    .replace(/(^|[\s(])\*(\S(?:[^*\n]*\S)?)\*(?=$|[\s).,!?:;])/gm, '$1$2')
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/(\d)\s*[\u2013\u2014]\s*(?=\d)/g, '$1 to ')
    .replace(/^[\u2013\u2014]\s*/gm, '• ')
    .replace(/[ \t]*[\u2013\u2014][ \t]*/g, ', ')
    .trim()
  const parts: string[] = []
  while (rest && parts.length < MAX_PARTS) {
    if (rest.length <= MAX_PART) {
      parts.push(rest)
      break
    }
    const head = rest.slice(0, MAX_PART)
    const breakAt = [head.lastIndexOf('\n'), head.lastIndexOf('. ') + 1, head.lastIndexOf(' ')]
    const cut = breakAt.find(index => index > MAX_PART / 2) ?? MAX_PART
    parts.push(rest.slice(0, cut).trim())
    rest = rest.slice(cut).trim()
  }
  return parts
}
