import type { Store } from './store'

const dollars = (usd: number) => `$${usd.toFixed(2)}`
const answers = (n: number) => `${n} ${n === 1 ? 'answer' : 'answers'}`

/** The reply to "usage?". It costs nothing, so it still works once the budget is gone. */
export function usageReport(store: Store, at: (ts: number) => string, limit: number) {
  const today = at(Date.now()).slice(0, 10)
  const month = today.slice(0, 7)
  const day = store.spend(today) ?? { usd: 0, answers: 0 }
  const total = store.spendSince(`${month}-01`)
  const names = store.names()
  const people = new Map<string, number>()
  for (const { at: ts, sender } of store.answersBySender()) {
    const name = names.get(sender)
    if (name && at(ts).startsWith(month)) people.set(name, (people.get(name) ?? 0) + 1)
  }
  const top = [...people].sort((a, b) => b[1] - a[1]).slice(0, 5)
  const each = total.answers ? `, about ${dollars(total.usd / total.answers)} each` : ''
  return [
    `Today: ${answers(day.answers)}, ${dollars(day.usd)} of ${dollars(limit)} (${Math.round((day.usd / limit) * 100)}%). It resets at midnight.`,
    `This month: ${answers(total.answers)}, ${dollars(total.usd)}${each}.`,
    ...(top.length ? [`Asked most: ${top.map(([name, n]) => `${name} ${n}`).join(', ')}.`] : []),
  ].join('\n')
}
