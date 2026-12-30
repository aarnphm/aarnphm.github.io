import { shiftIsoDay } from './local-date'
import { shelfMate, type ShelfBook } from './vault-shelf'

export const writingKinds = ['journal', 'notes', 'french'] as const
export type WritingKind = (typeof writingKinds)[number]

interface WritingNote {
  kind: WritingKind
  /** Absent on protected, private and draft notes. Their words reach the totals and nothing else. */
  topic?: string
  /** Only on notes that anyone can open. */
  title?: string
  slug?: string
}

/** Local cache written by `pnpm writing:sync`. Only the summaries below reach a page. */
export interface VaultWriting {
  notes: WritingNote[]
  /** One row per note and commit, oldest first. */
  changes: { date: string; note: number; words: number; started: boolean }[]
}

export interface WrappedWriting {
  first: string
  last: string
  words: number
  kinds: Record<WritingKind, number>
  book: ShelfBook
  topics: { name: string; words: number; notes: number }[]
  started: number
  /** Older notes that gained at least twenty words. */
  reworked: number
  days: number
  /** The public note with the most new words. */
  main?: { title: string; slug: string; words: number }
  week: { start: string; end: string; words: number; days: number[] }
  peak: { date: string; words: number }
  streak: number
}

const tagTopics: [topic: string, tags: RegExp][] = [
  ['French', /^fr$/],
  [
    'machine learning',
    /^(ml|llm|inference|interpretability|vllm|alignment|tsfm|transformers|models|rl|agents|sfwr4ml3)$/,
  ],
  ['philosophy', /^(philosophy|philos.*|consciousness|qualia|ethics|epistemology|longtermism)$/],
  ['mathematics', /^(math(\/.*)?|probability|statistics|compsci4x03|sfwr2fa3)$/],
  [
    'computing',
    /^(technical|cs|compilers|algorithm|gpu|hardware|asic|infrastructure|programming|database|sfwr.*|compsci.*)$/,
  ],
  ['science', /^(physics|astronomy|astron.*|biology|nature)$/],
]
/** Notes without a tag from the list. They count as words and are not shown as a topic. */
const unsorted = 'the rest'
const journal = /^(stream|dating|friends|index|mixed|vibes|posts\/|letters\/)/

export const kindOf = (note: string): WritingKind =>
  journal.test(note) ? 'journal' : note.startsWith('fr/') ? 'french' : 'notes'

export function topicOf(note: string, tags: readonly string[]) {
  if (kindOf(note) === 'journal') return 'life'
  return tagTopics.find(([, pattern]) => tags.some(tag => pattern.test(tag)))?.[0] ?? unsorted
}

/** The writing in a year (`2026`) or a month (`2026-07`), or nothing when there is too little. */
export function wrappedWriting(
  { notes, changes }: VaultWriting,
  period: string,
): WrappedWriting | undefined {
  const within = changes.filter(change => change.words && change.date.startsWith(period))
  const words = within.reduce((sum, change) => sum + change.words, 0)
  if (words < 1000) return
  const days = new Map<string, number>()
  const byNote = new Map<number, number>()
  const kinds = { journal: 0, notes: 0, french: 0 }
  for (const change of within) {
    days.set(change.date, (days.get(change.date) ?? 0) + change.words)
    byNote.set(change.note, (byNote.get(change.note) ?? 0) + change.words)
    kinds[notes[change.note].kind] += change.words
  }
  const topics = new Map<string, { name: string; words: number; notes: number }>()
  let main: WrappedWriting['main']
  for (const [index, count] of byNote) {
    const { topic, title, slug } = notes[index]
    if (!topic) continue
    if (title && slug && count > (main?.words ?? 0)) main = { title, slug, words: count }
    if (topic === unsorted) continue
    const total = topics.get(topic) ?? { name: topic, words: 0, notes: 0 }
    total.words += count
    total.notes++
    topics.set(topic, total)
  }
  const dates = [...days.keys()].sort()
  const at = (date: string) => days.get(date) ?? 0
  const opens = period.length === 4 ? period + '-01-01' : period + '-01'
  let week = { start: opens, end: opens, words: -1, days: [0] }
  let peak = dates[0]
  let streak = 0
  let run = 0
  for (const date of dates) {
    run = days.has(shiftIsoDay(date, -1)) ? run + 1 : 1
    streak = Math.max(streak, run)
    if (at(date) > at(peak)) peak = date
    // Seven days that end on a writing day, kept inside the period.
    const end = shiftIsoDay(date, -6) < opens ? shiftIsoDay(opens, 6) : date
    const start = shiftIsoDay(end, -6)
    const span = Array.from({ length: 7 }, (_, i) => at(shiftIsoDay(start, i)))
    const total = span.reduce((sum, n) => sum + n)
    if (total > week.words) week = { start, end, words: total, days: span }
  }
  const started = new Set(within.filter(change => change.started).map(change => change.note))
  return {
    first: dates[0],
    last: dates[dates.length - 1],
    words,
    kinds,
    book: shelfMate(words),
    topics: [...topics.values()]
      .filter(topic => topic.words >= 50)
      .sort((a, b) => b.words - a.words)
      .slice(0, 6),
    started: started.size,
    reworked: [...byNote].filter(([note, count]) => count >= 20 && !started.has(note)).length,
    days: days.size,
    main,
    week,
    peak: { date: peak, words: at(peak) },
    streak,
  }
}
