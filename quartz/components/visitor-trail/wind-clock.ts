// The wind's marks on the ground are CSS animations, and the crowns read the frame clock. A CSS
// animation counts from the moment it starts, so each one is moved to count from the frame clock's
// zero. Its delay then places it in the same loop of gusts the crowns read.
const names = new Set([
  'trail-weather-gust',
  'trail-weather-sweep',
  'trail-weather-paw',
  'trail-meadow-lean',
])

export function mountWindClock(scene: HTMLElement, signal: AbortSignal) {
  const align = (root: Element, subtree: boolean) => {
    for (const animation of root.getAnimations({ subtree }))
      if (
        'animationName' in animation &&
        names.has(animation.animationName as string) &&
        animation.playState === 'running' &&
        animation.startTime !== 0
      )
        animation.startTime = 0
  }
  scene.addEventListener(
    'animationstart',
    event => {
      if (names.has(event.animationName) && event.target instanceof Element)
        align(event.target, false)
    },
    { signal },
  )
  // A paused animation resumes from where it stopped, which is behind the clock by then.
  const watch = new MutationObserver(() => align(scene, true))
  watch.observe(scene, { attributes: true, attributeFilter: ['data-weather-motion'] })
  signal.addEventListener('abort', () => watch.disconnect(), { once: true })
  align(scene, true)
}
