export interface WrappedPlace {
  name: string
  sessions: number
  first: string
  last: string
}

/**
 * Each label is the cached reverse geocode of a session's start, sometimes a
 * region rather than a town. Virtual routes and unlabeled starts have no place.
 */
export function wrappedPlaces(
  sessions: readonly { date: string; location?: string | null; virtual?: boolean }[],
): WrappedPlace[] {
  const places = new Map<string, WrappedPlace>()
  for (const { date, location, virtual } of sessions) {
    const name = location?.trim()
    if (virtual || !name) continue
    const place = places.get(name)
    if (place) {
      place.sessions++
      if (date < place.first) place.first = date
      if (date > place.last) place.last = date
    } else {
      places.set(name, { name, sessions: 1, first: date, last: date })
    }
  }
  return [...places.values()].sort(
    (a, b) => b.sessions - a.sessions || a.name.localeCompare(b.name),
  )
}
