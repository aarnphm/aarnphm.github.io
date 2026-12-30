import { prepareRichInline, walkRichInlineLineRanges } from '@chenglou/pretext/rich-inline'

type Layout = { width: number; height: number; lines: number[] }

function fragments(p: HTMLParagraphElement) {
  const nodes: (Text | Element)[] = []
  function visit(node: Node) {
    if (node instanceof Text) {
      if (node.length) nodes.push(node)
      return
    }
    if (!(node instanceof Element) || getComputedStyle(node).display === 'none') return
    if (node.matches('.katex, sup, code')) nodes.push(node)
    else node.childNodes.forEach(visit)
  }
  visit(p)
  return nodes
}

function measure(p: HTMLParagraphElement, nodes: (Text | Element)[]): Layout {
  const box = p.getBoundingClientRect()
  const range = document.createRange()
  const lines: number[] = []
  let center = -Infinity
  // A single line can have several runs and raised note markers. Count the
  // rightmost edge once, treating each formula as a box, not its nested glyphs.
  for (const node of nodes) {
    if (node instanceof Text) range.selectNodeContents(node)
    const rects = node instanceof Text ? range.getClientRects() : node.getClientRects()
    for (const rect of rects) {
      if (!rect.width || !rect.height) continue
      const y = rect.top + rect.height / 2
      const right = rect.right - box.left
      if (Math.abs(y - center) < 12) {
        lines[lines.length - 1] = Math.max(lines[lines.length - 1], right)
      } else {
        lines.push(right)
        center = y
      }
    }
  }
  return { width: box.width, height: box.height, lines }
}

function score(lines: number[], width: number, inset: number) {
  let differences = 0
  for (let i = 1; i < lines.length - 1; i++) differences += Math.abs(lines[i] - lines[i - 1])
  const shortfall = Math.max(0, width / 4 - lines[lines.length - 1])
  return differences / Math.max(1, lines.length - 2) + shortfall / 4 + inset / 10
}

function shortlist(nodes: (Text | Element)[], width: number) {
  const prepared = prepareRichInline(
    nodes.map(node => {
      if (!(node instanceof Text)) return { width: node.getBoundingClientRect().width }
      const style = getComputedStyle(node.parentElement!)
      return {
        text: node.data,
        font: [style.fontStyle, style.fontWeight, style.fontSize, style.fontFamily].join(' '),
        letterSpacing: parseFloat(style.letterSpacing) || 0,
      }
    }),
  )
  const choices = [0, 2, 4, 6, 8, 10, 12].map(inset => {
    const lines: number[] = []
    walkRichInlineLineRanges(prepared, width - inset, line => lines.push(line.width))
    return { inset, count: lines.length, cost: score(lines, width, inset) }
  })
  return choices
    .filter(c => c.inset && c.count === choices[0].count)
    .sort((a, b) => a.cost - b.cost)
    .slice(0, 2)
}

function candidate(p: HTMLParagraphElement) {
  const style = getComputedStyle(p)
  if (
    style.direction !== 'ltr' ||
    style.textWrap !== 'pretty' ||
    style.maxInlineSize !== 'none' ||
    style.writingMode !== 'horizontal-tb' ||
    !['start', 'left'].includes(style.textAlign) ||
    p.clientHeight < 2.5 * parseFloat(style.lineHeight) ||
    p.clientWidth < 100
  )
    return
  const nodes = fragments(p)
  const base = measure(p, nodes)
  if (base.lines.length < 3 || Math.max(...base.lines) > base.width + 0.5) return
  const choices = shortlist(nodes, base.width)
  if (!choices.length) return
  return { p, nodes, base, choices, inset: 0, cost: score(base.lines, base.width, 0) }
}

function setInset(p: HTMLParagraphElement, inset: number) {
  p.style.maxInlineSize = inset ? `calc(100% - ${inset}px)` : ''
}

function fit(paragraphs: HTMLParagraphElement[], adjusted: Set<HTMLParagraphElement>) {
  const batch = paragraphs.map(candidate).filter(c => c !== undefined)
  // Pretext estimates default wrapping. Keep pretty enabled and verify both
  // candidates in the browser, grouping writes to avoid a reflow per paragraph.
  for (let i = 0; i < 2; i++) {
    for (const { p, choices } of batch) setInset(p, choices[i]?.inset ?? 0)
    for (const item of batch) {
      const { p, nodes, base, choices } = item
      const choice = choices[i]
      if (!choice) continue
      const { width, height, lines } = measure(p, nodes)
      if (
        Math.abs(width - (base.width - choice.inset)) > 0.5 ||
        Math.abs(base.height - height) > 0.5 ||
        lines.length !== base.lines.length ||
        Math.max(...lines) > width + 0.5 ||
        lines[lines.length - 1] < Math.min(base.width / 4, base.lines[base.lines.length - 1]) - 0.5
      )
        continue
      const cost = score(lines, base.width, choice.inset)
      if (cost < item.cost) {
        item.inset = choice.inset
        item.cost = cost
      }
    }
  }
  for (const { p, inset } of batch) {
    setInset(p, inset)
    if (inset) adjusted.add(p)
  }
}

export function mountReadingRag(
  article: HTMLElement,
  paragraphs: HTMLParagraphElement[],
  signal: AbortSignal,
) {
  const adjusted = new Set<HTMLParagraphElement>()
  const pending = new Set<HTMLParagraphElement>()
  let frame = 0
  let timer = 0
  let width = -1
  function drain() {
    frame = 0
    if (signal.aborted || !article.isConnected) return
    const batch = Array.from(pending).slice(0, 3)
    for (const p of batch) {
      pending.delete(p)
      visible.unobserve(p)
    }
    try {
      fit(batch, adjusted)
    } catch {
      for (const p of batch) setInset(p, 0)
      dispose()
      return
    }
    if (pending.size) frame = requestAnimationFrame(drain)
  }
  const visible = new IntersectionObserver(
    entries => {
      for (const { target, isIntersecting } of entries) {
        if (!(target instanceof HTMLParagraphElement)) continue
        if (isIntersecting) pending.add(target)
        else pending.delete(target)
      }
      if (pending.size && !frame) frame = requestAnimationFrame(drain)
    },
    { rootMargin: '240px 0px' },
  )
  const resize = new ResizeObserver(([entry]) => {
    if (entry.contentRect.width === width) return
    width = entry.contentRect.width
    refresh()
  })
  function reset() {
    clearTimeout(timer)
    cancelAnimationFrame(frame)
    frame = 0
    visible.disconnect()
    visible.takeRecords()
    pending.clear()
    for (const p of adjusted) setInset(p, 0)
    adjusted.clear()
  }
  function refresh() {
    reset()
    timer = window.setTimeout(() => {
      for (const p of paragraphs) visible.observe(p)
    }, 150)
  }
  function dispose() {
    reset()
    resize.disconnect()
    document.fonts.removeEventListener('loadingdone', refresh)
  }
  signal.addEventListener('abort', dispose, { once: true })
  document.fonts.addEventListener('loadingdone', refresh)
  resize.observe(article)
}
