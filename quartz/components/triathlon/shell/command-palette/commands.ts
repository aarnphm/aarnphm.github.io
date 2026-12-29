import type { TriView } from '../../../pages/triathlon-panels'
import type { TriathlonContext } from '../../runtime/context'

export interface Cmd {
  label: () => string
  hint: string | (() => string)
  keys: string
  run: () => void
}

const pageHints: Record<TriView | 'feed', string> = {
  tools: 'gears',
  calc: 'race · gears · PSI',
  analytics: 'charts',
  maps: 'routes',
  calendar: 'races · training',
  feed: 'all activities',
  on: 'by date',
  fun: 'High Park · solver · wrapped',
}

export const TRI_PAGES = [
  { path: '/triathlon', label: 'triathlon', hint: 'overview' },
  ...Object.entries(pageHints).map(([view, hint]) => ({
    path: view === 'feed' ? '/triathlon/on?view=feed' : `/triathlon/${view}`,
    label: view === 'calc' ? 'calculator' : view,
    hint,
  })),
]

export function calendarCommands(
  root: HTMLElement,
  context: TriathlonContext,
  close: () => void,
): Cmd[] {
  const openCalendar = (): void => {
    if (root.dataset.triView) return
    const button = root.querySelector<HTMLButtonElement>('.tri-calendar-btn')
    if (!button) return
    if (!root.classList.contains('tri-calendar-open')) button.click()
  }

  const commands: Cmd[] = []
  const calendarSet = root.querySelector<HTMLElement>('[data-calendar-set]')
  if (!calendarSet) return commands
  const sourceScope = calendarSet.closest<HTMLElement>('.tri-calendar-panel') ?? calendarSet
  for (const source of ['races', 'training']) {
    const button = sourceScope.querySelector<HTMLButtonElement>(
      `[data-calendar-source-select="${source}"]`,
    )
    if (!button) continue
    commands.push({
      label: () =>
        context.formatter.text(source === 'races' ? 'race calendar' : 'training calendar'),
      hint: () => context.formatter.text('calendar source'),
      keys: `calendar ${source} TrainingPeaks schedule week courses entraînement calendrier`,
      run: () => {
        close()
        openCalendar()
        button.click()
        button.focus({ preventScroll: true })
      },
    })
  }
  const calendar = calendarSet.querySelector<HTMLElement>('[data-calendar-year]:not([hidden])')
  if (!calendar) return commands
  const showRaces = (): void => {
    sourceScope.querySelector<HTMLButtonElement>('[data-calendar-source-select="races"]')?.click()
  }
  for (const view of ['list', 'year']) {
    const button = calendar.querySelector<HTMLButtonElement>(`[data-calendar-select="${view}"]`)
    if (!button) continue
    commands.push({
      label: () => `${context.formatter.text('calendar')} · ${context.formatter.text(view)}`,
      hint: () => context.formatter.text('calendar view'),
      keys: `calendar ${view} ${view === 'list' ? 'liste' : 'année'} races events calendrier`,
      run: () => {
        close()
        openCalendar()
        showRaces()
        button.click()
        button.focus({ preventScroll: true })
      },
    })
  }
  for (const opener of calendar.querySelectorAll<HTMLButtonElement>(
    '.tri-calendar-event-heading [data-calendar-card-open]',
  )) {
    const row = opener.closest<HTMLElement>('.tri-calendar-event')
    const date = row?.querySelector<HTMLElement>('.tri-calendar-date')
    const name = opener.textContent ?? ''
    commands.push({
      label: () => name,
      hint: () => date?.getAttribute('aria-label') ?? context.formatter.text('date pending'),
      keys: `${name} ${row?.querySelector('.tri-calendar-event-meta')?.textContent ?? ''} ${row?.querySelector('.tri-calendar-format')?.textContent ?? ''} race event course calendar calendrier`,
      run: () => {
        close()
        openCalendar()
        showRaces()
        if (opener.getAttribute('aria-expanded') !== 'true') opener.click()
      },
    })
  }
  const download = calendar.querySelector<HTMLAnchorElement>('.tri-calendar-download')
  if (download)
    commands.push({
      label: () => context.formatter.text('download calendar'),
      hint: '.ics',
      keys: 'download calendar ics export races events télécharger calendrier',
      run: () => {
        close()
        download.click()
      },
    })
  return commands
}
