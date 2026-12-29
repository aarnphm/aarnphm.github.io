export type Person = { fbid: string; username: string; full_name: string; nickname: string | null }

const MAX_NAME = 40

/** Folds styled letters to plain ones and drops decoration: "⋆⁺₊✶ 𝕀𝕣𝕚𝕤" becomes "Iris". */
export function cleanName(raw: string) {
  return (
    raw
      .normalize('NFKC')
      .replace(/[^\p{L}\p{M}\p{N}\s'’._-]/gu, ' ')
      // Emoji leave invisible marks behind, so keep a mark only on a letter or digit.
      .replace(/\p{Variation_Selector}|(?<![\p{L}\p{M}\p{N}])\p{M}+/gu, '')
      .replace(/\s+/g, ' ')
      .trim()
      .slice(0, MAX_NAME)
      .trim()
  )
}

/** Everything someone may be called, for lookups. */
export function namesOf(person: Person) {
  return [person.nickname, cleanName(person.full_name), person.username].filter(
    name => !!name,
  ) as string[]
}

/** What the bot calls someone: their chosen nickname, else their full name. */
export function displayName(person: Person) {
  return person.nickname || cleanName(person.full_name) || person.username
}
