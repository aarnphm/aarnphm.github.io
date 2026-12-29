import type { BestEffortCategory, BestEffortEntry, BestEffortsBlock } from './best-efforts'
import { triathlonActivityHref } from './triathlon-date-route'

export interface WrappedRecord {
  sport: 'run' | 'bike'
  label: string
  seconds: number
  date: string
  href: string
  /** Seconds taken off the previous log best. Null for a first mark, tie or period-only best. */
  improvementS: number | null
}

const road = new Set(['5K', '10K', '10 mile', 'Half marathon', 'Marathon'])
const bike = new Set(['10K', '40K', '90K', '180K'])
const short = new Set(['400m', '1K', '1 mile'])

function periodMark(
  category: BestEffortCategory,
  ids: ReadonlySet<string>,
): WrappedRecord | undefined {
  if (!category.label) return
  let historical = Infinity
  let fastest: BestEffortEntry | undefined
  let improvementS: number | null = null
  // Analytics orders these chronologically. Earlier sessions outside this edition
  // still set the benchmark; the first observed mark is a baseline, not a PR.
  for (const entry of category.efforts) {
    if (ids.has(entry.id) && (!fastest || entry.value < fastest.value)) {
      fastest = entry
      improvementS =
        Number.isFinite(historical) && entry.value < historical ? historical - entry.value : null
    }
    historical = Math.min(historical, entry.value)
  }
  if (!fastest) return
  const href = triathlonActivityHref(fastest.date, fastest.id)
  if (!href) return
  return {
    sport: category.sport,
    label: category.label,
    seconds: fastest.value,
    date: fastest.date,
    href,
    improvementS,
  }
}

/** Fastest recorded elapsed splits from Garden's distance traces, one per distance. */
export function wrappedRecords(block: BestEffortsBlock, ids: ReadonlySet<string>): WrappedRecord[] {
  const records = (sport: WrappedRecord['sport'], labels: Set<string>) =>
    block.categories.flatMap(category => {
      if (
        category.sport !== sport ||
        category.group !== 'distance' ||
        !category.label ||
        !labels.has(category.label)
      )
        return []
      const record = periodMark(category, ids)
      return record ? [record] : []
    })
  const run = records('run', road)
  if (run.length) return run
  const track = records('run', short)
  return track.length ? track : records('bike', bike)
}
