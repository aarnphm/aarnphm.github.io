import type { Store } from '../chat/store'
import { type Clock, fromLocal, toCsv } from '../text'
import { integer, number, string, text, type Tool, ToolError } from '../tool'

const REPEATS = ['daily', 'weekdays', 'weekly', 'monthly'] as const
type Repeat = (typeof REPEATS)[number]
type Task = {
  id: number
  message_id: string
  sender: string
  text: string
  /** The local time of the first run. Later ones are counted from it, so they never drift. */
  first: string
  repeat: Repeat | null
  /** When it runs next. Empty once it is finished. */
  at: number | null
}

const MAX_TASKS = 20
const MAX_TEXT = 500
const MAX_AHEAD_MS = 366 * 24 * 60 * 60_000
const LOCAL = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$/

/** What people asked the bot to do later. A task that is due becomes a job, like a question. */
export class Tasks {
  constructor(
    private storage: DurableObjectStorage,
    private store: Store,
    private at: Clock,
  ) {
    storage.sql.exec(`CREATE TABLE IF NOT EXISTS tasks (
      id INTEGER PRIMARY KEY AUTOINCREMENT, message_id TEXT NOT NULL, sender TEXT NOT NULL,
      text TEXT NOT NULL, first TEXT NOT NULL, repeat TEXT, at INTEGER
    )`)
  }

  /** Queues what is due. After a long pause a repeated task runs once, not once per missed day. */
  queueDue() {
    const now = Date.now()
    this.storage.transactionSync(() => {
      for (const task of this.waiting()) {
        if (task.at! > now) break
        this.store.addJob(`task:${task.id}:${task.at}`, task.sender)
        const next = task.repeat ? nextRun(task.first, task.repeat, now, this.at) : null
        this.storage.sql.exec('UPDATE tasks SET at = ? WHERE id = ?', next, task.id)
      }
    })
  }

  /** When the bot has to be awake for the next one. */
  next() {
    return this.waiting()[0]?.at ?? null
  }

  /** The task behind a job, as the request that is answered. */
  request(jobId: string) {
    const [, id, due] = /^task:(\d+):(\d+)$/.exec(jobId) ?? []
    if (!id) return null
    const task = this.storage.sql
      .exec<Task>('SELECT * FROM tasks WHERE id = ?', Number(id))
      .toArray()[0]
    if (!task) return null
    const { sender, message_id } = task
    const text = `(scheduled task, due ${this.at(Number(due))}) ${task.text}`
    return { sender, text, plain: task.text, edited: 0, reply_to: message_id, ts: Date.now() }
  }

  /** A question that is answered again, after an edit or an error, sets its tasks again too. */
  dropFrom(messageId: string) {
    this.storage.sql.exec('DELETE FROM tasks WHERE message_id = ? AND at IS NOT NULL', messageId)
  }

  csv() {
    const names = this.store.names()
    const rows = this.waiting().map(task => [
      task.id,
      this.at(task.at!),
      task.repeat ?? 'once',
      names.get(task.sender) ?? 'someone',
      task.text,
    ])
    return rows.length ? toCsv(['id', 'next', 'repeats', 'set_by', 'task'], rows) : ''
  }

  /** The reply to "tasks?". */
  report() {
    const names = this.store.names()
    const lines = this.waiting().map(task => {
      const when = `${this.at(task.at!)}${task.repeat ? `, ${task.repeat}` : ''}`
      return `${task.id}. ${when} (${names.get(task.sender) ?? 'someone'}): ${task.text}`
    })
    if (!lines.length) return 'Nothing is scheduled. Try "remind us Friday at 5 to book".'
    return ['Scheduled:', ...lines, 'Tell me which one to cancel or change.'].join('\n')
  }

  tools(sender: string, messageId: string): Tool[] {
    return [
      {
        name: 'schedule_task',
        description:
          'Does something later, once or regularly: at that time you get the task and post the result in the chat. Use it for reminders and for things like a weekly summary.',
        properties: {
          task: string(
            'What to do then, as a full instruction to yourself: who it is for, and every detail you will need.',
          ),
          at: string('The first time, in the chat\'s time zone, as "YYYY-MM-DD HH:MM".'),
          repeat: {
            type: 'string',
            enum: REPEATS,
            description: 'Leave it out for a task that runs once.',
          },
        },
        required: ['task', 'at'],
        run: args => this.add(sender, messageId, args),
      },
      {
        name: 'cancel_task',
        description: 'Cancels a scheduled task. To change one, cancel it and schedule a new one.',
        properties: { id: integer('Its id in tasks.csv.') },
        required: ['id'],
        run: args => {
          const id = number(args.id) ?? -1
          const sql = 'DELETE FROM tasks WHERE id = ? AND at IS NOT NULL RETURNING text'
          const gone = this.storage.sql.exec<{ text: string }>(sql, id).toArray()[0]
          if (!gone) throw new ToolError(`there is no scheduled task ${id}`)
          return `Cancelled: ${gone.text}`
        },
      },
    ]
  }

  private add(sender: string, messageId: string, args: Record<string, unknown>) {
    const [task, first] = [text(args.task).trim(), text(args.at).trim()]
    const repeat = REPEATS.find(name => name === args.repeat) ?? null
    if (!task || task.length > MAX_TEXT) {
      throw new ToolError(`task is needed, and has to be under ${MAX_TEXT} characters`)
    }
    const ts = LOCAL.test(first) ? fromLocal(first, this.at) : NaN
    if (Number.isNaN(ts)) throw new ToolError('at has to look like 2026-12-31 17:00')
    const now = this.at(Date.now())
    if (first < now) throw new ToolError(`that time has passed, because it is ${now}`)
    if (ts > Date.now() + MAX_AHEAD_MS) throw new ToolError('that is more than a year away')
    if (this.waiting().length >= MAX_TASKS) {
      throw new ToolError(`there are already ${MAX_TASKS} tasks, so cancel one first`)
    }
    this.storage.sql.exec(
      'INSERT INTO tasks (message_id, sender, text, first, repeat, at) VALUES (?, ?, ?, ?, ?, ?)',
      messageId,
      sender,
      task,
      first,
      repeat,
      ts,
    )
    return `Scheduled for ${this.at(ts)}${repeat ? `, then ${repeat}` : ''}.`
  }

  private waiting() {
    return this.storage.sql
      .exec<Task>('SELECT * FROM tasks WHERE at IS NOT NULL ORDER BY at, id')
      .toArray()
  }
}

/** The first run after a moment, at the same local time as the first one. */
function nextRun(first: string, repeat: Repeat, after: number, at: Clock) {
  const [date = '', time = ''] = first.split(' ')
  for (let n = 1; ; n++) {
    const day = new Date(`${date}T00:00Z`)
    if (repeat === 'monthly') {
      const wanted = day.getUTCDate()
      // Day 0 is the last day of the month before, so the 31st becomes the 30th or 28th.
      day.setUTCMonth(day.getUTCMonth() + n + 1, 0)
      day.setUTCDate(Math.min(wanted, day.getUTCDate()))
    } else {
      day.setUTCDate(day.getUTCDate() + n * (repeat === 'weekly' ? 7 : 1))
    }
    if (repeat === 'weekdays' && day.getUTCDay() % 6 === 0) continue
    const ts = fromLocal(`${day.toISOString().slice(0, 10)} ${time}`, at)
    if (ts > after) return ts
  }
}
