import { setupHomePanel } from '../shell/panels'

const calendarAnchor = (): boolean =>
  /^#calendar(?:(?:-|#)(?:list|year|notation|\d{4}(?:-year|-notation)?|race-[a-z0-9-]+|training(?:-\d{4}-\d{2}-\d{2})?(?:-(?:list|week|month|notation))?))?$/.test(
    window.location.hash,
  )

export const setupCalendarPanel = (root: HTMLElement) =>
  setupHomePanel(root, 'calendar', { matchesHash: calendarAnchor })
