import { type ChatLog, QueryError } from './chat-log'

const string = (description: string) => ({ type: 'string', description })
const integer = (description: string) => ({ type: 'integer', description })
const person = string('Only messages from this person: a name or username from people.csv.')
const after = string('Start time, included: YYYY-MM-DD or YYYY-MM-DD HH:MM, in the chat time zone.')
const before = string('End time, not included, in the same form.')

const LOOKUPS = [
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

/** The only thing the model can change, and only ever for the person asking. */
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
  run: (name: string, args: Record<string, unknown>) => string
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

/** `rename` is null when the caller must not change anything, as in a dry run. */
export function toolbox(log: ChatLog, rename: ((nickname: string) => string) | null): Toolbox {
  const run = (name: string, args: Record<string, unknown>) => {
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
    if (name === SAVE_NICKNAME.name && rename) return rename(String(args.nickname ?? ''))
    return `Error: there is no tool called ${name}.`
  }
  return {
    definitions: rename ? [...LOOKUPS, SAVE_NICKNAME] : LOOKUPS,
    run(name, args) {
      try {
        return run(name, args)
      } catch (error) {
        if (error instanceof QueryError) return `Error: ${error.message}.`
        throw error
      }
    },
  }
}
