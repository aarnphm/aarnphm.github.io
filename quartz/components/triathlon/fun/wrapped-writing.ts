import type { WrappedWriting } from '../../../util/vault-writing'
import type { WrappedStory } from './wrapped-stories'
import { shortDate } from '../../../util/triathlon-card/metric-text'

const number = (n: number) => n.toLocaleString('en-US')
const count = (n: number, noun: string) => `${number(n)} ${noun}${n === 1 ? '' : 's'}`
const day = (date: string) => shortDate(date).toLowerCase()

export function writingStories(writing: WrappedWriting, monthly: boolean): WrappedStory[] {
  const { words, book, kinds, topics, started, reworked, main, week, peak } = writing
  const range: [string, string] = [writing.first, writing.last]
  const gap = words - book.words
  const most = main && { text: main.title, href: '/' + main.slug }
  const stories: WrappedStory[] = [
    {
      id: 'words',
      range,
      label: 'words',
      value: count(words, 'word'),
      headline: `${book.title}, ${gap < 0 ? 'minus' : 'plus'} ${number(Math.abs(gap))}.`,
      caption: `${book.title} runs ${count(book.words, 'word')}. This is everything new in the vault, without imports, transcripts, saved links or code.`,
      facts: [
        ['posts, stream', number(kinds.journal)],
        ['notes', number(kinds.notes)],
        ['French', number(kinds.french)],
      ],
      link: { text: 'stream', href: '/stream' },
    },
  ]
  const [top, ...others] = topics
  if (others.length)
    stories.push({
      id: 'topics',
      range,
      label: 'topics',
      value: top.name,
      headline: `${count(top.words, 'word')} in ${count(top.notes, 'note')}.`,
      caption: `Each note counts once, under its first matching tag. Posts and the stream are filed under life.`,
      facts: others.slice(0, 3).map(topic => [topic.name, number(topic.words)]),
      link: most,
    })
  if (started + reworked)
    stories.push({
      id: 'notes',
      range,
      label: 'notes',
      value: started ? count(started, 'new note') : count(reworked, 'note'),
      headline: started
        ? `and ${count(reworked, 'older one')} reworked.`
        : 'reworked, and none started.',
      caption:
        `Something new went into the vault on ${count(writing.days, 'day')}.` +
        (main ? ` ${main.title} grew the most, by ${count(main.words, 'word')}.` : ''),
      facts: [
        ['started', number(started)],
        ['reworked', number(reworked)],
        ['writing days', number(writing.days)],
      ],
      link: most,
    })
  stories.push({
    id: 'burst',
    range,
    label: 'busiest week',
    value: count(week.words, 'word'),
    headline: `${day(week.start)} to ${day(week.end)}.`,
    caption: `${Math.round((100 * week.words) / words)}% of the ${monthly ? 'month' : 'year'} in seven days. Words land on the day they were committed.`,
    facts: [
      ['best day', day(peak.date)],
      ['that day', number(peak.words)],
      ['days in a row', number(writing.streak)],
    ],
  })
  return stories
}
