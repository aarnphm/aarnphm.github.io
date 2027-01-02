import type { Variant } from '../budget'
import type { Self } from '../chat/commands'
import type { ChatLog } from '../chat/log'
import { type Clock, toCsv } from '../text'

const RECENT = 40
/** The model cannot keep to "one in five" by itself: it uses an emoji every time or never. */
const EMOJI_EVERY = 5
/** Instagram caps a message at 1,000 characters. */
export const MAX_PART = 950
const MAX_PARTS = 4

/** What the bot wrote itself, which changes about once a day. */
export const knowledge = (reference: string | null, about: string) =>
  `reference.md\n${reference ?? '(nothing yet)'}\n\nabout.csv\n${about}`

/** Where the model starts: small CSV tables, then the request. It looks up the rest itself. */
export function buildInput(options: {
  variant?: Variant
  log: ChatLog
  members: Set<string>
  self: Self
  asker: string
  request: string
  edited: boolean
  quiet: boolean
  quoted: { sender: string; text: string; media: number | null } | undefined
  /** The summary, or only its newest lines when a primer has the rest. */
  summary: string
  primed?: boolean
  notes: string
  tasks: string
  reference: string | null
  about: string
  at: Clock
}) {
  const {
    log,
    members,
    self,
    asker,
    request,
    edited,
    quiet,
    quoted,
    summary,
    notes,
    tasks,
    about,
    reference,
    at,
  } = options
  const facts = [
    ['now', at(Date.now())],
    ['weekday', new Date(`${at(Date.now()).slice(0, 10)}T12:00Z`).toUTCString().slice(0, 3)],
    ['your_name', self.name],
    ...(self.names.length > 1 ? [['your_names', self.names.join(', ')]] : []),
    ['your_username', self.username],
    ['asker', log.name(asker)],
    ...log.facts(asker),
    ...(edited ? [['request_was_edited', 'yes']] : []),
    ...(quiet ? [['may_stay_quiet', 'yes']] : []),
    ['emoji', log.usedEmoji(self.fbid, EMOJI_EVERY - 1) ? 'not this time' : 'due'],
    ...(quoted
      ? [
          ['asker_replies_to', log.name(quoted.sender)],
          ['message_replied_to', quoted.text],
          ['id_for_view_media', quoted.media],
        ]
      : []),
  ]
  const title = options.primed
    ? 'chat.csv, newer lines'
    : 'chat.csv (older messages, up to the last time in it)'
  const history = summary && `${title}\n${summary}`
  const saved = `notes.csv\n${notes}`
  const learned = knowledge(reference, about)
  const schedule = tasks && `tasks.csv\n${tasks}`
  const days = `days.csv\n${log.daysCsv()}`
  const people = `people.csv\n${log.peopleCsv(members)}`
  const current = `facts.csv\n${toCsv(['field', 'value'], facts)}`
  // The dry-run control isolates the old order. Keep saved notes before generated memory
  // and changing activity counts so consecutive questions can reuse the longest prefix.
  const sections =
    options.variant === 'control'
      ? [history, current, people, learned, saved, schedule, days]
      : [saved, !options.primed && learned, history, schedule, days, people, current]
  return [
    ...sections.filter(Boolean),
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
