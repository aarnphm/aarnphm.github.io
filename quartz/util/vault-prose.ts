/** The words someone reads in a note: no frontmatter, code, maths, tables, embeds or quoted passages. */
export function proseLines(markdown: string): string[][] {
  const body = markdown
    .replace(/^\uFEFF?---\r?\n[\s\S]*?\r?\n---[ \t]*(?:\r?\n|$)/, '')
    .replace(/<!--[\s\S]*?-->|%%[\s\S]*?%%/g, ' ')
  const lines: string[][] = []
  let fence = ''
  let math = false
  let meta = -1
  let quoted: 'callout' | 'quote' | undefined
  for (const raw of body.split(/\r?\n/)) {
    const mark = /^[\s>]*(?:[-*+]\s+)?(`{3,}|~{3,})/.exec(raw)?.[1]
    if (fence) {
      if (mark?.startsWith(fence)) fence = ''
      continue
    }
    if (mark) {
      fence = mark
      continue
    }
    const dollars = raw.split('$$').length - 1
    if (math || dollars) {
      if (dollars % 2) math = !math
      continue
    }
    const indent = raw.search(/\S/)
    if (indent < 0) {
      quoted = undefined
      continue
    }
    if (meta >= 0 && indent > meta) continue
    meta = /^\s*- \[meta\]:/.test(raw) ? indent : -1
    if (meta >= 0) continue
    if (/^\s*>/.test(raw)) {
      if (/^\s*>\s*\[!/.test(raw)) quoted = 'callout'
      quoted ??= 'quote'
      if (quoted === 'quote') continue
    } else quoted = undefined
    if (/^[\s>]*\|/.test(raw)) continue
    const text = raw
      .replace(/!\[\[[^\]]*\]\]|!\[[^\]]*\]\([^)]*\)/g, ' ')
      .replace(/\[\[(?:[^\]|]*\|)?([^\]]*)\]\]/g, '$1')
      .replace(/\]\([^)]*\)/g, '] ')
      .replace(/\[[^\]]*@[\w:-]+[^\]]*\]|\[![\w-]+\][+-]?/g, ' ')
      .replace(/https?:\/\/\S+|<[^>]+>|`[^`]*`|\$[^$]*\$|\{\{|\}\}/g, ' ')
      .normalize('NFC')
      .toLowerCase()
    const words = text.match(/\p{L}[\p{L}\p{M}]*(?:['’-]\p{L}[\p{L}\p{M}]*)*/gu)
    if (words) lines.push(words)
  }
  return lines
}

const span = 5

function* phrases(words: string[]) {
  for (let i = 0; i < words.length; i++)
    yield words.slice(Math.max(0, i - span + 1), i + 1).join(' ')
}

/**
 * Counts words the vault has not held before. Every word is keyed by the four before it, so a
 * moved paragraph, a revert or a re-wrapped file adds nothing, and an edit adds what it changed.
 */
export class NewWords {
  readonly #seen = new Set<string>()

  learn(lines: string[][]) {
    for (const words of lines) for (const phrase of phrases(words)) this.#seen.add(phrase)
  }

  count(lines: string[][]) {
    let total = 0
    for (const words of lines) {
      let run = 0
      for (const phrase of phrases(words)) {
        if (!this.#seen.has(phrase)) {
          this.#seen.add(phrase)
          run++
          continue
        }
        // The four old words after an edit also sit in phrases that are new.
        total += run && Math.max(1, run - span + 1)
        run = 0
      }
      total += run
    }
    return total
  }
}
