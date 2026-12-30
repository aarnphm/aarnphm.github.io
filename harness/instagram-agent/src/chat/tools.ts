import type { ChatLog } from './log'
import { between, integer, list, string, strings, text, type Tool } from '../tool'
import { cleanName } from './people'
import { MAX_ROWS, type Store } from './store'

/** Finds what was said when the exact words are not known. */
export const searchTool = (log: ChatLog): Tool => ({
  name: 'search_chat',
  description:
    'Finds messages by their words, and returns the newest matches as CSV with the messages around them. It ignores case and accents, and also finds words that are a letter or two away from yours, so it catches typos. It does not know what words mean, so pass other words, slang, abbreviations and languages that people may have used.',
  properties: {
    terms: strings('Words or short phrases. A message matches when it has any of them.'),
    context: integer('Messages to include on each side of every match, 0 to 10. Default 2.'),
    limit: integer('Most matches to return, 1 to 100. Default 30.'),
  },
  required: ['terms'],
  run: args =>
    log.search(list(args.terms), between(args.context, 0, 10, 2), between(args.limit, 1, 100, 30)),
})

/** Reads and counts exactly. The model writes the query. */
export const queryTool = (store: Store, until: number): Tool => ({
  name: 'query_chat',
  description: `Runs one SQLite SELECT on every message in the chat, and returns CSV with at most ${MAX_ROWS} rows. Use it to read a stretch of the chat, and for anything about who, how many, how often or when. To find a topic by its words, use search_chat.

Table chat(n, id, ts, time, name, reply_to, text):
- n: the exact position in the chat, 1 for the first message. Use it for order and for what surrounds a message.
- id: the message id, as in the other tables. It does not follow time.
- ts: milliseconds. time: local time as YYYY-MM-DD HH:MM, which compares as text.
- name: exactly as in people.csv. reply_to: the id of the message being answered, or NULL.

SELECT * FROM chat WHERE time BETWEEN '2026-12-28 19:50' AND '2026-12-28 20:10' ORDER BY n
SELECT * FROM chat WHERE n BETWEEN (SELECT n - 20 FROM chat WHERE id = 1234) AND (SELECT n + 20 FROM chat WHERE id = 1234) ORDER BY n
SELECT name, COUNT(*) AS messages FROM chat WHERE time >= '2026-12-28' GROUP BY name ORDER BY messages DESC`,
  properties: { sql: string('One SELECT statement.') },
  required: ['sql'],
  run: args => store.query(text(args.sql), until),
})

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
