import type { TriathlonContext } from '../runtime/context'
import { createNavigationResource } from '../runtime/data'
import { toggleTriUnit } from '../runtime/preferences'
import { setupHomePanel } from '../shell/panels'
import { setupBikePlan } from './bike-plan'
import { setupHighParkHover } from './high-park'
import { setupHighParkTerrain } from './high-park-terrain'
import { setupRunWalkSolver } from './run-walk'

function mountFun(root: HTMLElement, context: TriathlonContext) {
  const imperial = () => context.presentation.distance === 'imperial'
  const cleanups = [
    setupHighParkHover(root, { imperial, toggle: () => toggleTriUnit(context.preferences) }),
    setupHighParkTerrain(root, imperial, context.signal),
    setupRunWalkSolver(root, { imperial, pace: context.pace }),
    setupBikePlan(root, imperial),
  ]
  return () => {
    for (const cleanup of cleanups) cleanup?.()
  }
}

export function setupFun(root: HTMLElement, context: TriathlonContext) {
  if (root.dataset.triView === 'fun') return mountFun(root, context)
  if (!root.querySelector('.tri-fun-btn')) return null

  // Keep the lap traces out of the home page. Reuse the standalone view once per navigation.
  const content = createNavigationResource(context.signal, async response => {
    const page = new DOMParser().parseFromString(await response.text(), 'text/html')
    const view = page.querySelector<HTMLElement>('[data-tri-view="fun"] .tri-hp')
    const toolbar = view?.querySelector<HTMLElement>('.tri-fun-toolbar')
    if (!view || !toolbar) throw new Error('Missing triathlon fun view')
    return { view, toolbar }
  })
  let unmount: (() => void) | undefined
  const onOpen = async (panel: HTMLElement) => {
    if (unmount) return
    const header = panel.querySelector('.tri-ana-bar')
    const body = panel.querySelector('.tri-ana-body')
    const status = body?.querySelector('[role="status"] span')
    const link = body?.querySelector<HTMLAnchorElement>('a')
    if (!header || !body || !status || !link) return
    status.textContent = 'loading…'
    const result = await content.load(link.href)
    if (context.signal.aborted || unmount || panel.getAttribute('aria-hidden') === 'true') return
    if (result.status !== 'ready') {
      status.textContent = 'couldn’t load fun.'
      return
    }
    header.prepend(result.value.toolbar)
    body.replaceChildren(result.value.view)
    unmount = mountFun(root, context)
  }
  const detach = setupHomePanel(root, 'fun', { onOpen })
  return () => {
    detach?.()
    unmount?.()
  }
}
