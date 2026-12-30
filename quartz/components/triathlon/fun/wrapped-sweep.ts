import {
  createTrailRevealClip,
  trailRevealProgress,
  trailThemeDuration,
} from '../../visitor-trail/scene-reveal'

const frames = 36
let running: ViewTransition | undefined

/** When the edge gets this far, both as shares of the whole: trailRevealProgress run backwards. */
const arrival = (reach: number) => 0.5 - Math.sin(Math.asin(1 - 2 * Math.min(1, reach)) / 3)

/**
 * Changes the pane behind the pixel circle that the homepage changes theme with. The new look
 * opens out of the button, and closes back into it.
 */
export function sweep(button: HTMLElement, pane: HTMLElement, open: boolean, update: () => void) {
  running?.skipTransition()
  if (
    document.hidden ||
    matchMedia('(prefers-reduced-motion: reduce)').matches ||
    typeof document.startViewTransition !== 'function'
  )
    return update()

  const middle = (element: Element) => {
    const { left, top, width, height } = element.getBoundingClientRect()
    return { x: left + width / 2, y: top + height / 2 }
  }
  const origin = middle(button)
  const { left, top, right, bottom } = pane.getBoundingClientRect()
  const radius = Math.hypot(
    Math.max(origin.x - left, right - origin.x),
    Math.max(origin.y - top, bottom - origin.y),
  )
  const clip = createTrailRevealClip(innerWidth, innerHeight, origin, radius)
  const root = document.documentElement
  root.dataset.wrapSweep = open ? 'open' : 'close'
  const transition = document.startViewTransition(() => {
    update()
    // Each prop drops in as the edge passes it.
    for (const prop of pane.querySelectorAll<HTMLElement>('.tri-wrap-props img')) {
      const { x, y } = middle(prop)
      const reach = Math.hypot(x - origin.x, y - origin.y) / radius
      prop.style.animationDelay = arrival(reach) * trailThemeDuration + 'ms'
    }
  })
  running = transition
  let edge: Animation | undefined
  transition.ready.then(
    () => {
      edge = root.animate(
        Array.from({ length: frames + 1 }, (_, i) => ({
          clipPath: clip(trailRevealProgress(open ? i / frames : 1 - i / frames)),
          easing: 'steps(1)',
        })),
        {
          duration: trailThemeDuration,
          fill: 'both',
          pseudoElement: `::view-transition-${open ? 'new' : 'old'}(root)`,
        },
      )
    },
    () => {},
  )
  void transition.finished.finally(() => {
    // A held last frame would clip the site's next page transition too.
    edge?.cancel()
    if (running !== transition) return
    running = undefined
    delete root.dataset.wrapSweep
  })
}
