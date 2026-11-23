import { autoUpdate, computePosition, flip, offset, shift } from '@floating-ui/dom'
import { useEffect, useLayoutEffect, useRef, useState } from 'preact/hooks'
import type { TriathlonFormatter } from '../runtime/formatter'
import { TRAINING_CALENDAR_SESSION_API } from '../../../util/training-calendar-access'
import { requestTrainingCalendarSession } from './session'

/**
 * The calendar password prompt, placed under its trigger, for a view that shows a private plan in
 * place. `onUnlock` runs once the session opens; the host loads the plan and posts `unlocked`.
 */
export const TrainingCalendarUnlock = ({
  id,
  formatter,
  onUnlock,
}: {
  id: string
  formatter: TriathlonFormatter
  onUnlock: () => void
}) => {
  const { text } = formatter
  const trigger = useRef<HTMLButtonElement>(null)
  const prompt = useRef<HTMLDivElement>(null)
  const field = useRef<HTMLInputElement>(null)
  const request = useRef<AbortController | null>(null)
  // Counts the openings; zero while closed. A hide and a show in one task fire one `toggle`, so a
  // boolean would not change and the prompt would stay hidden. Each count runs the placement again.
  const [shown, setShown] = useState(0)
  const open = shown > 0
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')

  useEffect(() => () => request.current?.abort(), [])

  // Placed before it shows, so focusing the field cannot scroll to the unplaced prompt.
  useLayoutEffect(() => {
    const anchor = trigger.current
    const panel = prompt.current
    if (!shown || !anchor || !panel) return
    let live = true
    let focused = false
    const stop = autoUpdate(anchor, panel, async () => {
      const { x, y } = await computePosition(anchor, panel, {
        placement: 'bottom-start',
        strategy: 'fixed',
        middleware: [offset(6), flip({ padding: 8 }), shift({ padding: 8 })],
      })
      if (!live || !panel.matches(':popover-open')) return
      Object.assign(panel.style, { left: `${x}px`, top: `${y}px`, visibility: 'visible' })
      if (focused) return
      focused = true
      field.current?.focus({ preventScroll: true })
    })
    return () => {
      live = false
      stop()
    }
  }, [shown])

  // Escape closes the prompt before any panel that holds it, including capture-phase handlers.
  useEffect(() => {
    if (!open) return
    const onKey = (event: KeyboardEvent): void => {
      if (event.key !== 'Escape' || event.isComposing) return
      event.preventDefault()
      event.stopImmediatePropagation()
      if (prompt.current?.matches(':popover-open')) prompt.current.hidePopover()
      trigger.current?.focus({ preventScroll: true })
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [open])

  const submit = async (event: SubmitEvent): Promise<void> => {
    event.preventDefault()
    const input = field.current
    if (busy || !input) return
    const password = input.value
    input.value = ''
    request.current?.abort()
    const current = new AbortController()
    request.current = current
    setBusy(true)
    setMessage('')
    // A retry starts in the field, also after a pointer submit left focus on the button.
    const fail = (reason: string): void => {
      setBusy(false)
      setMessage(reason)
      if (prompt.current?.matches(':popover-open')) input.focus({ preventScroll: true })
    }
    try {
      const session = await requestTrainingCalendarSession(password, current.signal)
      if (current.signal.aborted) return
      if (!session.ok) {
        fail(session.message)
        return
      }
      setBusy(false)
      if (prompt.current?.matches(':popover-open')) prompt.current.hidePopover()
      onUnlock()
    } catch {
      if (!current.signal.aborted) fail('Calendar access is unavailable. Try again later.')
    }
  }

  // Tabbing away closes the prompt. Focus that moves to the trigger keeps it open, since a press on
  // the trigger focuses it before `popovertarget` toggles the prompt shut.
  const leave = (event: FocusEvent): void => {
    const next = event.relatedTarget
    const panel = prompt.current
    if (!panel?.matches(':popover-open') || !(next instanceof Node)) return
    if (next !== trigger.current && !panel.contains(next)) panel.hidePopover()
  }

  const label = text('unlock calendar')
  const actions = [text('unlock'), text('unlocking…')]
  return (
    <>
      <button
        ref={trigger}
        type="button"
        class="tri-calendar-unlock-trigger"
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={id}
        popovertarget={id}
        onFocusOut={leave}
      >
        {label}
      </button>
      <div
        ref={prompt}
        id={id}
        class="tri-calendar-unlock"
        role="dialog"
        popover="auto"
        aria-label={label}
        onBeforeToggle={event => {
          if (event.newState !== 'open') return
          event.currentTarget.style.visibility = 'hidden'
          setMessage('')
        }}
        onToggle={event => {
          const opened = event.newState === 'open'
          setShown(count => (opened ? count + 1 : 0))
        }}
        onFocusOut={leave}
      >
        <form
          method="post"
          action={TRAINING_CALENDAR_SESSION_API}
          aria-busy={busy}
          onSubmit={event => void submit(event)}
        >
          <label for={`${id}-password`}>{text('calendar password')}</label>
          <div class="tri-calendar-unlock-field">
            {/* Busy states stay focusable (read-only, aria-disabled), so focus never drops. */}
            <input
              ref={field}
              id={`${id}-password`}
              name="password"
              type="password"
              autoComplete="current-password"
              required
              maxLength={256}
              readOnly={busy}
              aria-describedby={`${id}-status`}
            />
            <button
              type="submit"
              aria-disabled={busy}
              style={{ '--unlock-ch': Math.max(...actions.map(action => action.length)) }}
            >
              {busy ? actions[1] : actions[0]}
            </button>
          </div>
          <p id={`${id}-status`} class="tri-calendar-unlock-status" role="status">
            {message && text(message)}
          </p>
        </form>
      </div>
    </>
  )
}
