import type { View } from './page'
import { type ChatLog, QueryError } from './chat-log'

const string = (description: string) => ({ type: 'string', description })
const integer = (description: string) => ({ type: 'integer', description })
const person = string('Only messages from this person: a name or username from people.csv.')
const after = string('Start time, included: YYYY-MM-DD or YYYY-MM-DD HH:MM, in the chat time zone.')
const before = string('End time, not included, in the same form.')

const LOOKUPS = [
  {
    type: 'function',
    name: 'zoom',
    description:
      'Opens a line of chat.csv into the two finer lines it was made from. A line that starts with 0/ opens into its messages, with their ids. Open several at once.',
    parameters: {
      type: 'object',
      properties: { line: string('The name in the first column, such as "3/12" or "0/-5".') },
      required: ['line'],
    },
  },
  {
    type: 'function',
    name: 'search_chat',
    description:
      'Finds messages that contain any of the terms, and returns the newest matches as CSV. Matching is plain text and ignores case, so pass several likely spellings, slang, abbreviations and languages at once.',
    parameters: {
      type: 'object',
      properties: {
        terms: { type: 'array', items: { type: 'string' }, description: 'Words or short phrases.' },
        person,
        after,
        before,
        context: integer('Messages to include on each side of every match, 0 to 10. Default 2.'),
        limit: integer('Most matches to return, 1 to 100. Default 30.'),
      },
      required: ['terms'],
    },
  },
  {
    type: 'function',
    name: 'read_chat',
    description:
      'Reads messages in order as CSV. Use around_id to see what surrounds a message, from_id to continue, or after and before for a time range. With none of them it returns the newest messages.',
    parameters: {
      type: 'object',
      properties: {
        around_id: integer('Centre on this message id.'),
        from_id: integer('Start at this message id.'),
        after,
        before,
        person,
        limit: integer('Most messages to return, 1 to 400. Default 150.'),
      },
    },
  },
  {
    type: 'function',
    name: 'count_messages',
    description:
      'Counts messages by person, day or hour of the day, over the whole log or a part of it. Use it for who, when and how often, because counting rows by eye goes wrong.',
    parameters: {
      type: 'object',
      properties: {
        by: { type: 'string', enum: ['person', 'day', 'hour'] },
        terms: {
          type: 'array',
          items: { type: 'string' },
          description: 'Count only messages that contain any of these.',
        },
        person,
        after,
        before,
      },
      required: ['by'],
    },
  },
]

const OPEN_LINK = {
  type: 'function',
  name: 'open_link',
  description:
    'Opens a web page that someone posted in the chat or in the request, and returns it as Markdown. A long page comes in parts: read on with from, or pass find to get only the passages with those words. Looking at the same page again is quick and free. For Instagram posts and reels use view_media.',
  parameters: {
    type: 'object',
    properties: {
      url: string('The link, exactly as posted.'),
      find: {
        type: 'array',
        items: { type: 'string' },
        description: 'Words or short phrases to look for on the page. Any of them can match.',
      },
      from: integer('Start at this character. Default 0.'),
    },
    required: ['url'],
  },
}

const VIEW_MEDIA = {
  type: 'function',
  name: 'view_media',
  description:
    'Looks at a photo, a video, or a shared Instagram post or reel, with its sound, and describes it. It works on messages whose text starts with [photo], [video], [photos] or [shared]. Text after "seen:" in a message is an earlier description.',
  parameters: {
    type: 'object',
    properties: {
      message_id: integer('The id of the message.'),
      question: string('Something specific to look for. Leave it out for a general description.'),
    },
    required: ['message_id'],
  },
}

const SHOW_FORMULA = {
  type: 'function',
  name: 'show_formula',
  description:
    'Draws one formula as a picture that is sent right after your message. Use it when plain characters cannot show the formula clearly.',
  parameters: {
    type: 'object',
    properties: {
      latex: string(
        'The formula in LaTeX for KaTeX, without dollar signs. Put several lines in one aligned block.',
      ),
      plain: string(
        'The same formula in plain characters such as x², √ and ≤. It is sent if the picture cannot be.',
      ),
    },
    required: ['latex', 'plain'],
  },
}

const memoryName = string('A short name, such as "saturday-badminton".')

const READ_MEMORY = {
  type: 'function',
  name: 'read_memory',
  description: 'Reads one of your saved notes in full. memories.csv lists them.',
  parameters: { type: 'object', properties: { name: memoryName }, required: ['name'] },
}

export const SAVE_MEMORY = {
  type: 'function',
  name: 'save_memory',
  description:
    'Saves a note that stays for later. An existing note with that name is replaced, so read it first and keep what still holds.',
  parameters: {
    type: 'object',
    properties: {
      name: memoryName,
      about: string('One line that says what is in it, to find it by.'),
      text: string('The note, under 1,500 characters.'),
    },
    required: ['name', 'about', 'text'],
  },
}

export const FORGET_MEMORY = {
  type: 'function',
  name: 'forget_memory',
  description: 'Deletes a saved note.',
  parameters: { type: 'object', properties: { name: memoryName }, required: ['name'] },
}

/** Only ever for the person asking. */
const SAVE_NICKNAME = {
  type: 'function',
  name: 'save_nickname',
  description:
    'Saves what the person asking wants to be called from now on. Call it only when they ask for that themselves. It cannot rename anyone else.',
  parameters: {
    type: 'object',
    properties: {
      nickname: string('The nickname, or an empty string to go back to their full name.'),
    },
    required: ['nickname'],
  },
}

export type Toolbox = {
  definitions: object[]
  run: (name: string, args: Record<string, unknown>) => Promise<string>
}
type Actions = {
  web: boolean
  rename: ((nickname: string) => string) | null
  zoom: (line: string) => string
  readMemory: (name: string) => string
  /** Null when nothing may change, as in a dry run. */
  changeMemory: {
    save: (name: string, about: string, text: string) => string
    forget: (name: string) => string
  } | null
  showFormula: (latex: string, plain: string) => Promise<string>
  openLink: (url: string, view: View) => Promise<string>
  viewMedia: (id: number, question: string) => Promise<string>
}

const text = (value: unknown) => (typeof value === 'string' && value ? value : undefined)
const list = (value: unknown) => (Array.isArray(value) ? value.map(String) : [])
const number = (value: unknown) => {
  const parsed = Number(value)
  return value === undefined || value === null || !Number.isFinite(parsed)
    ? undefined
    : Math.trunc(parsed)
}
const between = (value: unknown, low: number, high: number, fallback: number) =>
  Math.min(high, Math.max(low, number(value) ?? fallback))

export function toolbox(log: ChatLog, actions: Actions): Toolbox {
  const { rename, changeMemory } = actions
  const run = async (name: string, args: Record<string, unknown>) => {
    const range = { person: text(args.person), after: text(args.after), before: text(args.before) }
    if (name === 'search_chat') {
      const context = between(args.context, 0, 10, 2)
      return log.search({
        ...range,
        terms: list(args.terms),
        context,
        limit: between(args.limit, 1, 100, 30),
      })
    }
    if (name === 'read_chat') {
      return log.read({
        ...range,
        around_id: number(args.around_id),
        from_id: number(args.from_id),
        limit: between(args.limit, 1, 400, 150),
      })
    }
    if (name === 'count_messages') {
      const by = args.by === 'day' || args.by === 'hour' ? args.by : 'person'
      return log.count({ ...range, terms: list(args.terms), by })
    }
    if (name === OPEN_LINK.name) {
      const view = { find: list(args.find), from: number(args.from) ?? 0 }
      return actions.openLink(text(args.url) ?? '', view)
    }
    if (name === VIEW_MEDIA.name) {
      return actions.viewMedia(number(args.message_id) ?? -1, text(args.question) ?? '')
    }
    if (name === SAVE_NICKNAME.name && rename) return rename(String(args.nickname ?? ''))
    if (name === SHOW_FORMULA.name) {
      return actions.showFormula(text(args.latex) ?? '', text(args.plain) ?? '')
    }
    if (name === 'zoom') return actions.zoom(text(args.line) ?? '')
    if (name === READ_MEMORY.name) return actions.readMemory(text(args.name) ?? '')
    if (name === SAVE_MEMORY.name && changeMemory) {
      const [topic, about, note] = [args.name, args.about, args.text].map(arg => text(arg) ?? '')
      return changeMemory.save(topic!, about!, note!)
    }
    if (name === FORGET_MEMORY.name && changeMemory) {
      return changeMemory.forget(text(args.name) ?? '')
    }
    return `Error: there is no tool called ${name}.`
  }
  return {
    definitions: [
      ...LOOKUPS,
      OPEN_LINK,
      VIEW_MEDIA,
      SHOW_FORMULA,
      READ_MEMORY,
      ...(changeMemory ? [SAVE_MEMORY, FORGET_MEMORY] : []),
      ...(rename ? [SAVE_NICKNAME] : []),
      ...(actions.web ? [{ type: 'google_search' }] : []),
    ],
    async run(name, args) {
      try {
        return await run(name, args)
      } catch (error) {
        if (error instanceof QueryError) return `Error: ${error.message}.`
        throw error
      }
    },
  }
}
