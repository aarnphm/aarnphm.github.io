const chords = new Map([
  ['a', 'analytics'],
  ['c', 'calc'],
  ['e', 'calendar'],
  ['m', 'map'],
  ['u', 'fun'],
])

export const OPEN_PANEL_SELECTOR = Array.from(chords.values(), name => `.tri-${name}-open`).join(
  ', ',
)

function closePanel(root: HTMLElement, name: string) {
  // Analytics' × goes back one level from comparison; its scrim closes the whole panel.
  const selector = name === 'analytics' ? '.tri-analytics-scrim' : `.tri-${name}-close`
  root.querySelector<HTMLElement>(selector)?.click()
}

export function closeHomePanels(root: HTMLElement, except?: string) {
  for (const name of chords.values()) {
    if (except !== name && root.classList.contains(`tri-${name}-open`)) closePanel(root, name)
  }
}

export function toggleHomePanel(root: HTMLElement, key: string): boolean {
  const name = chords.get(key)
  if (!name) return false
  if (root.classList.contains(`tri-${name}-open`)) closePanel(root, name)
  else {
    closeHomePanels(root)
    root.querySelector<HTMLButtonElement>(`.tri-${name}-btn`)?.click()
  }
  return true
}

export function setupHomePanel(
  root: HTMLElement,
  name: 'calendar' | 'fun',
  options: { matchesHash?: () => boolean; onOpen?: (panel: HTMLElement) => void },
): (() => void) | null {
  if (root.dataset.triView) return null
  const prefix = `tri-${name}`
  const button = root.querySelector<HTMLButtonElement>(`.${prefix}-btn`)
  const panel = root.querySelector<HTMLElement>(`.${prefix}-panel`)
  const scrim = root.querySelector<HTMLElement>(`.${prefix}-scrim`)
  const closeButton = panel?.querySelector<HTMLButtonElement>(`.${prefix}-close`)
  if (!button || !panel || !closeButton || !scrim) return null

  const openClass = `${prefix}-open`
  const open = () => {
    closeHomePanels(root, name)
    root.classList.add(openClass)
    panel.setAttribute('aria-hidden', 'false')
    button.setAttribute('aria-expanded', 'true')
    panel.focus({ preventScroll: true })
    options.onOpen?.(panel)
  }
  const close = () => {
    if (!root.classList.contains(openClass)) return
    root.classList.remove(openClass)
    panel.setAttribute('aria-hidden', 'true')
    button.setAttribute('aria-expanded', 'false')
    if (options.matchesHash?.()) {
      const url = new URL(window.location.href)
      url.hash = ''
      window.history.replaceState(window.history.state, '', url)
    }
    // The compact home footer hides some triggers, though their shortcuts stay active.
    const target = button.getClientRects().length
      ? button
      : root.querySelector<HTMLButtonElement>('.tri-cmdk-trigger')
    target?.focus({ preventScroll: true })
  }

  const controller = new AbortController()
  const { signal } = controller
  button.addEventListener('click', open, { signal })
  closeButton.addEventListener('click', close, { signal })
  scrim.addEventListener('click', close, { signal })
  panel.addEventListener(
    'keydown',
    event => {
      if (event.key !== 'Tab' || event.defaultPrevented) return
      // The available controls change as a pane loads or a different tab opens.
      const controls = Array.from(
        panel.querySelectorAll<HTMLElement>(
          'a[href], button, input, select, textarea, summary, [tabindex]',
        ),
      ).filter(
        el =>
          el.tabIndex >= 0 &&
          !el.matches(':disabled, [inert] *') &&
          el.checkVisibility({ visibilityProperty: true }),
      )
      const first = controls[0]
      const last = controls.at(-1)
      if (!first || !last) return
      const edge = event.shiftKey ? first : last
      if (event.target !== edge && event.target !== panel) return
      event.preventDefault()
      ;(event.shiftKey ? last : first).focus()
    },
    { signal },
  )
  document.addEventListener(
    'keydown',
    event => {
      if (event.key !== 'Escape' || event.defaultPrevented || !root.classList.contains(openClass))
        return
      event.preventDefault()
      close()
    },
    { signal },
  )
  if (options.matchesHash) {
    const followHash = () => {
      if (options.matchesHash?.()) open()
    }
    window.addEventListener('hashchange', followHash, { signal })
    followHash()
  }
  return () => controller.abort()
}
