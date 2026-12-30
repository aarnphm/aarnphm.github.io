// The last stretch of a margin entry's leader (fr-margins.inline.ts): from the text's edge to the
// number it points at. It runs until it meets something and opens a small gap around each upright
// in its way, a section's rail or the border of a callout or quotation, as Locher breaks his. It
// ends just before the number, or before the list marker that stands in front of it.

/** the leader stops this short of the number or the list marker */
const REACH = 3
/** the space it leaves on either side of an upright */
const BREAK = 2
/** a stretch shorter than this reads as a speck, so it is not drawn */
const SPECK = 3
/** inside a table the cells between would be crossed: only a dash this long, before the number */
const DASH = 6

/** where the marker hung outside `li` begins, or null when it draws none */
function markerLeft(li: HTMLElement): number | null {
  const style = getComputedStyle(li)
  if (style.listStylePosition !== 'outside' || style.listStyleType === 'none') return null
  const left = li.getBoundingClientRect().left
  const em = parseFloat(style.fontSize)
  // no API gives a ::marker's box. A bullet's outer edge stands within 1.2em of the text; a
  // number takes its digits, the period and a space
  const list = li.parentElement
  if (!(list instanceof HTMLOListElement)) return left - 1.2 * em
  const last = list.start + list.childElementCount - 1
  return left - (0.6 * String(last).length + 0.7) * em
}

/** the middle of every upright between the article's edge and `anchor`, in the viewport */
function uprights(anchor: HTMLElement, article: HTMLElement): number[] {
  const found: number[] = []
  for (let el: HTMLElement | null = anchor; el && el !== article; el = el.parentElement) {
    const border = parseFloat(getComputedStyle(el).borderLeftWidth)
    if (border > 0) found.push(el.getBoundingClientRect().left + border / 2)
    if (!el.matches('.collapse-body')) continue
    const line = el.querySelector(':scope > .collapse-rail > .collapse-line')
    const rect = line?.getBoundingClientRect()
    if (rect && rect.width > 0) found.push(rect.left + rect.width / 2)
  }
  return found
}

/**
 * The stretches that carry a leader from `from` to `mark`, as x pairs in the article's frame.
 * Empty when the number already stands at the text's edge.
 */
export function leaderStretches(
  mark: HTMLElement,
  anchor: HTMLElement,
  article: HTMLElement,
  from: number,
): [number, number][] {
  const origin = article.getBoundingClientRect().left
  const m = mark.getBoundingClientRect()
  let target = m.left
  // a marker is in the way only on its item's first line
  for (let li = anchor.closest('li'); li && article.contains(li); ) {
    if (m.top - li.getBoundingClientRect().top < 1.5 * m.height)
      target = Math.min(target, markerLeft(li) ?? target)
    li = li.parentElement?.closest('li') ?? null
  }
  const table = anchor.closest<HTMLElement>('.table-container, table')
  if (table) target = Math.min(target, table.getBoundingClientRect().left)
  if (Math.round(m.left - origin) <= 0) return []

  const stretches: [number, number][] = []
  let x = from
  const draw = (to: number) => {
    if (to - x >= SPECK) stretches.push([x, to])
  }
  const end = Math.round(target - origin) - REACH
  for (const at of uprights(anchor, article)
    .map(at => at - origin)
    .sort((a, b) => a - b)) {
    if (at <= from || at >= end) continue
    draw(Math.floor(at) - BREAK)
    x = Math.max(x, Math.ceil(at) + BREAK)
  }
  draw(end)
  if (table) {
    const stop = Math.round(m.left - origin) - REACH
    if (stop - DASH > end) stretches.push([stop - DASH, stop])
  }
  return stretches
}
