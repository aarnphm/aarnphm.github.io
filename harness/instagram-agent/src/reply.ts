import type { StoredMessage, TranscriptRow } from './store'

const MAX_PART = 950
const MAX_PARTS = 4

export function clock(timeZone: string) {
  const format = new Intl.DateTimeFormat('sv-SE', {
    timeZone,
    dateStyle: 'short',
    timeStyle: 'short',
  })
  return (ts: number) => format.format(ts)
}

// One message is one line, so nobody can forge another person's line with a newline.
const oneLine = (text: string) => text.replace(/\s*\n\s*/g, ' / ')

function line(row: TranscriptRow, at: (ts: number) => string) {
  const quoted = row.reply_text
    ? ` (replying to ${row.reply_name}: "${oneLine(row.reply_text).slice(0, 80)}")`
    : ''
  return `[${at(row.ts)}] ${row.name}${quoted}: ${oneLine(row.text)}`
}

/** The model's whole input: the chat log, then who is asking. It contains no instructions. */
export function buildInput(options: {
  rows: TranscriptRow[]
  self: string
  selfName: string
  asker: string
  members: { name: string; username: string }[]
  note: string
  previousAt: number | null
  request: string
  quoted: StoredMessage | undefined
  quotedName: string
  at: (ts: number) => string
}) {
  const {
    rows,
    self,
    selfName,
    asker,
    members,
    note,
    previousAt,
    request,
    quoted,
    quotedName,
    at,
  } = options
  const facts = [
    `You are ${selfName} (@${self}) in this group chat. It is ${at(Date.now())}.`,
    `Others in the chat: ${members.map(({ name, username }) => `${name} (@${username})`).join(', ')}.`,
    previousAt ? `${asker} last wrote at ${at(previousAt)}.` : `${asker} has not written before.`,
    quoted ? `${asker} is replying to ${quotedName}'s message: "${oneLine(quoted.text)}"` : '',
    note,
    `${asker} to @${self}: ${request || '(only mentioned you)'}`,
  ]
  return `${rows.map(row => line(row, at)).join('\n')}\n\n${facts.filter(Boolean).join('\n')}`
}

/** Instagram shows Markdown literally and caps a message at 1,000 characters. */
export function toParts(answer: string) {
  let rest = answer
    .replace(/\*\*(.+?)\*\*/g, '$1')
    .replace(/^#{1,6} +/gm, '')
    .replace(/^\* /gm, '- ')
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
