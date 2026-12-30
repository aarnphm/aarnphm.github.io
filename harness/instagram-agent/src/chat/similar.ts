/** Ignores case, accents and styled letters. */
export const fold = (text: string) =>
  text
    .normalize('NFKD')
    .replace(/\p{M}+/gu, '')
    .toLowerCase()

const wordsOf = (text: string) => text.match(/[\p{L}\p{N}]+/gu) ?? []
/** Short words have too many neighbours: "cafe" is one letter from "care". */
const slips = (word: string) => (word.length < 5 ? 0 : word.length < 9 ? 1 : 2)

/** Every word that is used in the texts, to look up how people misspell one. */
export class Vocabulary {
  private words: Set<string>

  constructor(folded: string[]) {
    this.words = new Set(folded.flatMap(wordsOf))
  }

  /** The term and, if it is one word, the words that are a letter or two away from it. */
  spellings(term: string) {
    const [word, ...rest] = wordsOf(term)
    if (!word || rest.length) return [term]
    const allowed = slips(word)
    const close = [...this.words].filter(
      other =>
        !other.includes(word) && allowed > 0 && other[0] === word[0] && near(word, other, allowed),
    )
    return [term, ...close]
  }
}

/** Whether `a` becomes `b` with at most `most` letters added, dropped, changed or swapped. */
function near(a: string, b: string, most: number) {
  if (Math.abs(a.length - b.length) > most) return false
  let older: number[] = []
  let above = Array.from({ length: b.length + 1 }, (_, j) => j)
  for (let i = 1; i <= a.length; i++) {
    const row = [i]
    for (let j = 1; j <= b.length; j++) {
      const change = above[j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1)
      const swapped = i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]
      const swap = swapped ? older[j - 2]! + 1 : Infinity
      row.push(Math.min(change, swap, above[j]! + 1, row[j - 1]! + 1))
    }
    if (Math.min(...row) > most) return false
    older = above
    above = row
  }
  return above[b.length]! <= most
}
