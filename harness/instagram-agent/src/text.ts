type Cell = string | number | null | undefined

function cell(value: Cell) {
  // One row is one line, so nobody can forge another person's row with a newline.
  const text = String(value ?? '').replace(/\s*\n\s*/g, ' / ')
  return /[",]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text
}

export function toCsv(header: string[], rows: Cell[][]) {
  return [header, ...rows].map(row => row.map(cell).join(',')).join('\n')
}

/** Times as people in the chat see them: YYYY-MM-DD HH:MM. They sort as text. */
export type Clock = (ts: number) => string

export function clock(timeZone: string): Clock {
  const format = new Intl.DateTimeFormat('sv-SE', {
    timeZone,
    dateStyle: 'short',
    timeStyle: 'short',
  })
  return ts => format.format(ts)
}

/** The moment that a clock shows this time. An hour that is skipped in spring moves to the next. */
export function fromLocal(time: string, at: Clock) {
  const utc = (text: string) => Date.parse(`${text.replace(' ', 'T')}Z`)
  const wanted = utc(time)
  let ts = wanted
  // Twice, because the first guess can be on the other side of a clock change.
  for (let i = 0; i < 2 && !Number.isNaN(ts); i++) ts += wanted - utc(at(ts))
  return ts
}
