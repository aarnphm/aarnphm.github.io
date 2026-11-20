export function trailSupported(): boolean {
  const browser: Navigator & { userAgentData?: { brands?: { brand: string }[] } } = navigator
  // Chromium omits client hints on plain HTTP, including local development over Tailscale.
  return (
    browser.userAgentData?.brands?.some(({ brand }) => brand === 'Chromium') ??
    (!isSecureContext && /\b(?:Headless)?Chrome\/\d/.test(browser.userAgent))
  )
}

// Keep the forest identity separate from visibility so a closed trail can reuse its trees.
export function trailSceneSeed(): number {
  const key = 'garden:trail-seed'
  const seed = Math.floor(Math.random() * 4294967296)
  try {
    const stored = localStorage.getItem(key)
    const previous = stored === null ? Number.NaN : Number(stored)
    if (Number.isInteger(previous) && previous >= 0 && previous <= 0xffffffff) return previous
    localStorage.setItem(key, String(seed))
  } catch {
    // A blocked store still gives the current page a usable scene.
  }
  return seed
}
