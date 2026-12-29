import type { ChatLog } from './log'
import type { Store } from './store'
import { between, integer, list, number, string, strings, text, type Tool } from '../tool'
import { cleanName } from './people'

const range = {
  person: string('Only messages from this person: a name or username from people.csv.'),
  after: string('Start time, included: YYYY-MM-DD or YYYY-MM-DD HH:MM, in the chat time zone.'),
  before: string('End time, not included, in the same form.'),
}
const rangeOf = (args: Record<string, unknown>) => ({
  person: text(args.person),
  after: text(args.after),
  before: text(args.before),
})

/** Ways to look through everything that was said. */
export const chatTools = (log: ChatLog): Tool[] => [
  {
    name: 'search_chat',
    description:
      'Finds messages that contain any of the terms, and returns the newest matches as CSV. Matching is plain text and ignores case, so pass several likely spellings, slang, abbreviations and languages at once.',
    properties: {
      terms: strings('Words or short phrases.'),
      ...range,
      context: integer('Messages to include on each side of every match, 0 to 10. Default 2.'),
      limit: integer('Most matches to return, 1 to 100. Default 30.'),
    },
    required: ['terms'],
    run: args =>
      log.search({
        ...rangeOf(args),
        terms: list(args.terms),
        context: between(args.context, 0, 10, 2),
        limit: between(args.limit, 1, 100, 30),
      }),
  },
  {
    name: 'read_chat',
    description:
      'Reads messages in order as CSV. Use around_id to see what surrounds a message, from_id to continue, or after and before for a time range. With none of them it returns the newest messages.',
    properties: {
      around_id: integer('Centre on this message id.'),
      from_id: integer('Start at this message id.'),
      ...range,
      limit: integer('Most messages to return, 1 to 400. Default 150.'),
    },
    run: args =>
      log.read({
        ...rangeOf(args),
        around_id: number(args.around_id),
        from_id: number(args.from_id),
        limit: between(args.limit, 1, 400, 150),
      }),
  },
  {
    name: 'count_messages',
    description:
      'Counts messages by person, day or hour of the day, over the whole log or a part of it. Use it for who, when and how often, because counting rows by eye goes wrong.',
    properties: {
      by: { type: 'string', enum: ['person', 'day', 'hour'] },
      terms: strings('Count only messages that contain any of these.'),
      ...range,
    },
    required: ['by'],
    run: args =>
      log.count({
        ...rangeOf(args),
        terms: list(args.terms),
        by: args.by === 'day' || args.by === 'hour' ? args.by : 'person',
      }),
  },
]

/** Only ever for the person asking. */
export const nicknameTool = (store: Store, asker: string): Tool => ({
  name: 'save_nickname',
  description:
    'Saves what the person asking wants to be called from now on. Call it only when they ask for that themselves. It cannot rename anyone else.',
  properties: {
    nickname: string('The nickname, or an empty string to go back to their full name.'),
  },
  required: ['nickname'],
  run(args) {
    const before = store.names().get(asker)
    const nickname = cleanName(text(args.nickname))
    if (text(args.nickname).trim() && !nickname) {
      return 'Not saved. It has no letters or digits in it.'
    }
    if (!store.saveNickname(asker, nickname)) {
      return `Not saved. Someone else here already goes by "${nickname}".`
    }
    return nickname
      ? `Saved. ${before} is now called "${nickname}".`
      : `Removed. ${before} is now called "${store.names().get(asker)}".`
  },
})
