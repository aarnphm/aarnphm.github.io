import { randomDomId } from '../../../util/dom-id'
import { anonymousVisitor } from '../visitor-name'

export type VisitorPhase = 'waiting' | 'arriving' | 'attending' | 'departing'

export function mountVisitorLabel(
  labels: HTMLElement,
  host: HTMLElement,
  { id, own }: { id: string; own: boolean },
  signal: AbortSignal,
) {
  const document = labels.ownerDocument
  const view = document.defaultView
  if (!view) throw new Error('The visitor label needs a window')
  const button = document.createElement('button')
  button.type = 'button'
  button.className = 'trail-visitor-label'
  button.dataset.visitorLabel = id
  const popover = document.createElement('div')
  popover.className = 'trail-visitor-popover'
  popover.popover = 'auto'
  popover.id = randomDomId('trail-visitor')
  const name = document.createElement('span')
  name.textContent = anonymousVisitor(id)
  const accessibleName = `${name.textContent}${own ? ' (you)' : ''}`
  popover.append(name)
  popover.setAttribute('role', 'tooltip')
  button.setAttribute('aria-describedby', popover.id)
  button.setAttribute('aria-expanded', 'false')
  labels.append(button, popover)

  const reposition = () => {
    if (!popover.matches(':popover-open')) return
    const rect = button.getBoundingClientRect()
    const popup = popover.getBoundingClientRect()
    popover.style.left = `${Math.max(8, Math.min(view.innerWidth - popup.width - 8, rect.left + rect.width / 2 - popup.width / 2))}px`
    popover.style.top = `${Math.max(8, rect.top - popup.height - 8)}px`
  }
  const reveal = () => {
    if (host.hidden || button.hidden) return
    popover.showPopover()
    button.setAttribute('aria-expanded', 'true')
    reposition()
  }
  const dismiss = () => {
    popover.hidePopover()
    button.setAttribute('aria-expanded', 'false')
  }
  const conceal = () => {
    if (!button.matches(':focus-visible')) dismiss()
  }
  button.addEventListener('pointerenter', reveal, { signal })
  button.addEventListener(
    'pointerleave',
    event => {
      if (event.pointerType !== 'touch') conceal()
    },
    { signal },
  )
  button.addEventListener('focus', reveal, { signal })
  button.addEventListener('blur', conceal, { signal })
  button.addEventListener('click', reveal, { signal })
  button.addEventListener(
    'keydown',
    event => {
      if (event.key !== 'Escape' || !popover.matches(':popover-open')) return
      event.preventDefault()
      event.stopPropagation()
      dismiss()
    },
    { signal },
  )
  popover.addEventListener(
    'toggle',
    () => button.setAttribute('aria-expanded', String(popover.matches(':popover-open'))),
    { signal },
  )
  return {
    render(left: number, top: number, phase: VisitorPhase, site: number, visible: boolean) {
      button.hidden = !visible
      button.style.left = `${left}px`
      button.style.top = `${top}px`
      button.dataset.phase = phase
      const activity =
        phase === 'attending' ? 'at' : phase === 'departing' ? 'leaving' : 'walking to'
      button.setAttribute('aria-label', `${accessibleName}, ${activity} camp ${site + 1}`)
      reposition()
    },
    reposition,
    hide: () => popover.hidePopover(),
    dispose() {
      popover.hidePopover()
      popover.remove()
      button.remove()
    },
  }
}
