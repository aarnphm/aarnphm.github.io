import type { TriathlonContext } from '../runtime/context'
import { defaultAnalyticsRange, type AnalyticsRange } from '../analytics/range'
import { el } from '../runtime/dom'
import {
  nextTriMapStyle,
  toggleTriMapStyle,
  toggleTriPanelsFullscreen,
  toggleTriPowerFilter,
  toggleTriUnit,
} from '../runtime/preferences'
import { calendarCommands, TRI_PAGES, type Cmd } from './command-palette/commands'
import { createPressurePalette } from './command-palette/pressure'

export { TRI_PAGES }
export {
  nextTirePressurePaletteStep,
  previousTirePressurePaletteStep,
  tirePressurePaletteSelectionIndex,
  type TirePressurePaletteStep,
} from './command-palette/pressure-steps'

export type SearchShortcut = { view: string; openClass?: string; search: string }

export const TRI_SEARCH_SHORTCUTS: SearchShortcut[] = [
  { view: 'maps', openClass: 'tri-map-open', search: '.tri-map .tri-map-search' },
  { view: 'on', search: '.tri-feed .tri-feed-search' },
]

export const isEditable = (el: HTMLElement): boolean => {
  const tag = el.tagName.toLowerCase()
  return (
    tag === 'input' ||
    tag === 'textarea' ||
    tag === 'select' ||
    el.isContentEditable ||
    el.closest('.search-container') !== null
  )
}

export const currentSearchShortcut = (root: HTMLElement): SearchShortcut | undefined => {
  const subView = root.dataset.triView
  if (subView) return TRI_SEARCH_SHORTCUTS.find(shortcut => shortcut.view === subView)
  return TRI_SEARCH_SHORTCUTS.find(
    shortcut => shortcut.openClass && root.classList.contains(shortcut.openClass),
  )
}

export const toggleSearchFocus = (root: HTMLElement, target: HTMLElement | null): boolean => {
  const shortcut = currentSearchShortcut(root)
  if (!shortcut) return false
  const search = root.querySelector<HTMLInputElement>(shortcut.search)
  if (!search) return false
  if (target && isEditable(target) && target !== search) return false
  if (document.activeElement === search) search.blur()
  else {
    // a panel can hide its search until asked; this lets it switch the search into view first
    search.dispatchEvent(new Event('tri:search-reveal'))
    search.focus()
    search.select()
  }
  return true
}

export const blurFocusedPanelSearch = (root: HTMLElement): boolean => {
  const shortcut = currentSearchShortcut(root)
  if (!shortcut?.openClass) return false
  const search = root.querySelector<HTMLInputElement>(shortcut.search)
  if (!search || document.activeElement !== search) return false
  search.blur()
  return true
}

export const nextMapMetricShortcutIndex = (
  shortcuts: readonly (string | undefined)[],
  activeIndex: number,
  key: string,
): number => {
  if (key.length !== 1 || shortcuts.length === 0) return -1
  const shortcut = key.toLowerCase()
  const start = activeIndex >= 0 && activeIndex < shortcuts.length ? activeIndex : -1
  for (let offset = 1; offset <= shortcuts.length; offset++) {
    const index = (start + offset) % shortcuts.length
    if (shortcuts[index]?.toLowerCase() === shortcut) return index
  }
  return -1
}

export const mapDetailMetricTabForKey = (
  root: HTMLElement,
  key: string,
): HTMLButtonElement | null => {
  if (key.length !== 1) return null
  const tablist = root.querySelector<HTMLElement>('.tri-map--detail .tri-map-tablist')
  if (!tablist) return null
  const tabs = Array.from(tablist.querySelectorAll<HTMLButtonElement>('.tri-map-tab'))
  const active = tabs.findIndex(tab => tab.getAttribute('aria-selected') === 'true')
  return (
    tabs[
      nextMapMetricShortcutIndex(
        tabs.map(tab => tab.dataset.shortcut),
        active,
        key,
      )
    ] ?? null
  )
}

export const setupCommandPalette = (root: HTMLElement, context: TriathlonContext): (() => void) => {
  const triggers = Array.from(root.querySelectorAll<HTMLButtonElement>('.tri-cmdk-trigger'))
  const activeTrigger = (): HTMLButtonElement | undefined =>
    triggers.find(trigger => !trigger.closest('[hidden], [inert]'))
  const id = 'tri-command-palette'
  for (const trigger of triggers) trigger.setAttribute('aria-controls', id)
  const overlay = el('div', 'tri-cmdk', undefined, { id, 'aria-hidden': 'true' })
  const box = el('div', 'tri-cmdk-box', undefined, {
    role: 'dialog',
    'aria-label': 'command palette',
  })
  const input = document.createElement('input')
  input.className = 'tri-cmdk-input'
  input.type = 'text'
  input.placeholder = 'go to page · toggle units...'
  input.setAttribute('aria-label', 'command')
  input.autocomplete = 'off'
  input.spellcheck = false
  const list = el('div', 'tri-cmdk-list', undefined, { role: 'listbox' })
  box.append(input, list)
  overlay.appendChild(box)
  root.appendChild(overlay)

  const commandHint = (command: Cmd): string =>
    typeof command.hint === 'function' ? command.hint() : command.hint

  const navTo = (path: string): void => {
    close()
    const url = new URL(path, window.location.toString())
    if (window.spaNavigate) window.spaNavigate(url)
    else window.location.href = url.toString()
  }

  let sel = 0
  let isOpen = false
  let returnFocus: HTMLElement | null = null
  const pressure = createPressurePalette(root, context, input, {
    close,
    navTo,
    showStep(index) {
      sel = index
      render(true)
    },
    refresh() {
      if (isOpen) render()
    },
  })

  const analyticsRange = (): AnalyticsRange =>
    root.dataset.triAnalyticsRange === 'all' || root.dataset.triAnalyticsRange === '60d'
      ? root.dataset.triAnalyticsRange
      : defaultAnalyticsRange(root.dataset.triView)

  const cmds: Cmd[] = [
    ...TRI_PAGES.map(p => ({
      label: () => p.label,
      hint: p.hint,
      keys: `go ${p.label} ${p.path}`,
      run: () => navTo(p.path),
    })),
    {
      label: () => 'gear ratios',
      hint: 'chainring × cassette',
      keys: 'gear ratio gearing chainring cassette drivetrain teeth',
      run: () => {
        const tab = root.querySelector<HTMLButtonElement>('[data-calc-tab="gear-ratios"]')
        if (tab) {
          close()
          tab.click()
        } else navTo('/triathlon/calc#gear-ratios')
      },
    },
    pressure.command,
    {
      label: () =>
        context.presentation.distance === 'imperial' ? 'imperial → metric' : 'metric → imperial',
      hint: 'units',
      keys: 'toggle units km mi miles kg lb imperial metric pace distance speed weight',
      run: () => {
        toggleTriUnit(context.preferences)
        render()
      },
    },
    {
      label: () =>
        context.formatter.text(
          context.presentation.powerSamples === 'exclude-zero'
            ? 'power averages · zeros excluded'
            : 'power averages · zeros included',
        ),
      hint: 'power',
      keys: 'power watts zero zeros include exclude coasting freewheel downhill traffic stop',
      run: () => {
        toggleTriPowerFilter(context.preferences)
        render()
      },
    },
    {
      label: () =>
        context.presentation.locale === 'fr' ? 'langue · english' : 'language · français',
      hint: 'locale',
      keys: 'language langue locale english french francais français en fr i18n',
      run: () => {
        context.preferences.update({ locale: context.presentation.locale === 'fr' ? 'en' : 'fr' })
        render()
      },
    },
    {
      label: () => {
        const next = nextTriMapStyle()
        return `map style · ${next === 'mono' ? 'monochrome' : next}`
      },
      hint: 'map',
      keys: 'map style roads streets monochrome mono satellite imagery mapbox route road',
      run: () => {
        toggleTriMapStyle()
        render()
      },
    },
    {
      label: () =>
        context.formatter.text(
          root.classList.contains('tri-panels-fullscreen')
            ? 'panels · windowed'
            : 'panels · full screen',
        ),
      hint: 'layout',
      keys: 'toggle panels fullscreen full screen windowed desktop mobile analytics map training calendar layout',
      run: () => {
        toggleTriPanelsFullscreen(root)
        render()
      },
    },
  ]

  if (root.querySelector('.tri-analytics'))
    cmds.push({
      label: () => context.formatter.text('analytics date range'),
      hint: () => context.formatter.text(analyticsRange() === '60d' ? 'last 60 days' : 'all data'),
      keys: 'analytics date range toggle history last 60 days 60d all data period période historique jours données',
      run: () => {
        context.events.dispatch('analyticsRange', {
          range: analyticsRange() === '60d' ? 'all' : '60d',
        })
        render()
      },
    })

  let items: Cmd[] = cmds
  const paint = (): void => {
    const rows = list.querySelectorAll<HTMLElement>('.tri-cmdk-row')
    rows.forEach((r, i) => {
      r.classList.toggle('tri-cmdk-row--on', i === sel)
      r.setAttribute('aria-selected', String(i === sel))
    })
    rows[sel]?.scrollIntoView({ block: 'nearest' })
  }
  const matchingCommands = (): Cmd[] => {
    const commands = [...cmds, ...calendarCommands(root, context, close)]
    const q = input.value.trim().toLowerCase()
    return q
      ? commands.filter(c => `${c.label()} ${commandHint(c)} ${c.keys}`.toLowerCase().includes(q))
      : commands
  }
  const render = (continuity = false): void => {
    items = pressure.commands() ?? matchingCommands()
    if (sel >= items.length) sel = Math.max(0, items.length - 1)
    list.replaceChildren(
      ...items.map((c, i) => {
        const row = el(
          'div',
          i === sel ? 'tri-cmdk-row tri-cmdk-row--on' : 'tri-cmdk-row',
          undefined,
          { role: 'option', 'aria-selected': String(i === sel) },
        )
        row.append(
          el('span', 'tri-cmdk-row-label', c.label()),
          el('span', 'tri-cmdk-row-hint', commandHint(c)),
        )
        row.addEventListener('mousemove', () => {
          if (sel !== i) {
            sel = i
            paint()
          }
        })
        row.addEventListener('click', () => c.run())
        return row
      }),
    )
    if (!items.length)
      list.appendChild(el('div', 'tri-cmdk-empty', context.formatter.text('no commands')))
    if (continuity) {
      list.classList.remove('tri-cmdk-list--continuity')
      void list.offsetWidth
      list.classList.add('tri-cmdk-list--continuity')
    }
  }
  const openPalette = (): void => {
    if (isOpen) return
    returnFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null
    isOpen = true
    pressure.reset()
    sel = 0
    render()
    overlay.classList.add('tri-cmdk--on')
    overlay.setAttribute('aria-hidden', 'false')
    for (const trigger of triggers) trigger.setAttribute('aria-expanded', 'true')
    input.focus()
  }
  function close(): void {
    if (!isOpen) return
    isOpen = false
    overlay.classList.remove('tri-cmdk--on')
    overlay.setAttribute('aria-hidden', 'true')
    for (const trigger of triggers) trigger.setAttribute('aria-expanded', 'false')
    input.blur()
    const previous = returnFocus?.isConnected ? returnFocus : activeTrigger()
    if (previous?.isConnected) previous.focus({ preventScroll: true })
    returnFocus = null
  }

  const togglePalette = (): void => {
    if (isOpen) close()
    else openPalette()
  }

  const onInput = (): void => {
    if (input.readOnly) return
    sel = 0
    render()
  }
  const onInputKey = (e: KeyboardEvent): void => {
    if (e.key === 'Escape') {
      e.preventDefault()
      e.stopPropagation()
      close()
    } else if (pressure.back(e.key)) {
      e.preventDefault()
    } else if (e.key === 'Enter') {
      e.preventDefault()
      items[sel]?.run()
    } else if (e.key === 'ArrowDown' || (e.ctrlKey && e.key.toLowerCase() === 'n')) {
      e.preventDefault()
      if (items.length) sel = (sel + 1) % items.length
      paint()
    } else if (e.key === 'ArrowUp' || (e.ctrlKey && e.key.toLowerCase() === 'p')) {
      e.preventDefault()
      if (items.length) sel = (sel - 1 + items.length) % items.length
      paint()
    }
  }
  const onDocKey = (e: KeyboardEvent): void => {
    if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === 'k') {
      e.preventDefault()
      e.stopImmediatePropagation()
      if (
        isOpen ||
        root.dataset.triView === 'analytics' ||
        root.classList.contains('tri-analytics-open') ||
        root.classList.contains('tri-calendar-open')
      ) {
        togglePalette()
        return
      }
      if (toggleSearchFocus(root, null) || currentSearchShortcut(root)) return
      if (root.matches('.tri-analytics-open, .tri-map-open, .tri-calc-open')) return
      togglePalette()
    }
  }
  const onScrim = (e: MouseEvent): void => {
    if (e.target === overlay) close()
  }
  input.addEventListener('input', onInput)
  input.addEventListener('keydown', onInputKey)
  overlay.addEventListener('mousedown', onScrim)
  for (const trigger of triggers) trigger.addEventListener('click', togglePalette)
  document.addEventListener('keydown', onDocKey, true)
  return () => {
    document.removeEventListener('keydown', onDocKey, true)
    for (const trigger of triggers) trigger.removeEventListener('click', togglePalette)
    close()
    overlay.remove()
  }
}
