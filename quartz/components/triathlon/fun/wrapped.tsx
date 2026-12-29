import { render } from 'preact'
import type { WrappedYear } from '../../../util/triathlon-wrapped'
import { triathlonHostLinkUrl, triathlonHostUrl } from '../../../util/triathlon-host'
import { buildSelect } from '../../controls/select'
import { printWrapped, wrappedFps, wrappedLoopMs } from './wrapped-print'
import { setupWrappedShare } from './wrapped-share'
import { stamp, wrappedStories } from './wrapped-stories'

const dwell = 7000
const periodId = (value: WrappedYear) =>
  value.month ? value.year + '.' + value.month : String(value.year)

export function setupWrapped(panel: HTMLElement, siteImperial: () => boolean, standalone: boolean) {
  const pane = panel.querySelector<HTMLElement>('#wrapped')
  const source = pane?.querySelector('.tri-wrap-data')
  const canvas = pane?.querySelector('canvas')
  const intro = pane?.querySelector<HTMLElement>('.tri-wrap-intro')
  const list = pane?.querySelector<HTMLElement>('.tri-wrap-index')
  const edition = pane?.querySelector<HTMLElement>('.tri-wrap-edition')
  const play = pane?.querySelector<HTMLButtonElement>('[data-wrap-play]')
  const motion = pane?.querySelector<HTMLButtonElement>('[data-wrap-motion]')
  const invert = pane?.querySelector<HTMLButtonElement>('[data-wrap-invert]')
  if (!pane || !source || !canvas || !intro || !list || !edition || !play || !motion || !invert)
    return null

  const editions: WrappedYear[] = JSON.parse(source.textContent ?? '[]')
  if (!editions.length) return null
  const events = new AbortController()
  const { signal } = events
  // Opening someone else's poster must never persist their units for the reader.
  let sharedUnit: boolean | undefined
  const imperial = () => sharedUnit ?? siteImperial()
  let year = editions[0]
  let stories = wrappedStories(year, imperial())
  let index = 0
  let dark = true
  let timer: number | undefined
  const hash = () =>
    `#wrapped-${periodId(year)}-${stories[index].id}-${dark ? 'ink' : 'paper'}-${imperial() ? 'mi' : 'km'}`
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const dialog = pane.closest('.tri-fun-panel')
  let visible = false
  let animate = !reduced.matches
  let frame = 0
  let phase = 0
  let draw: ((phase: number) => void) | undefined
  const syncMotion = () => {
    if (signal.aborted) return
    cancelAnimationFrame(frame)
    motion.toggleAttribute('data-paused', !animate)
    motion.title = animate ? 'pause animation' : 'resume animation'
    motion.setAttribute('aria-label', motion.title)
    if (
      !visible ||
      !animate ||
      document.hidden ||
      pane.hidden ||
      dialog?.getAttribute('aria-hidden') === 'true'
    )
      return
    const start = performance.now() - phase * wrappedLoopMs
    let last = -1
    const step = (now: number) => {
      const t = Math.max(0, now - start)
      const tick = Math.floor((t * wrappedFps) / 1000)
      if (tick !== last) {
        last = tick
        phase = (t % wrappedLoopMs) / wrappedLoopMs
        draw?.(phase)
      }
      frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
  }
  const paint = () => {
    draw = printWrapped(canvas, year, stories, index, dark)
    draw(phase)
    syncMotion()
  }
  const visibility = new IntersectionObserver(entries => {
    // One chapter tap can take the canvas out of view and back in the same batch.
    visible = entries[entries.length - 1].isIntersecting
    syncMotion()
  })
  visibility.observe(canvas)
  reduced.addEventListener(
    'change',
    () => {
      animate = !reduced.matches
      syncMotion()
    },
    { signal },
  )
  motion.addEventListener(
    'click',
    () => {
      animate = !animate
      syncMotion()
    },
    { signal },
  )
  const pause = () => {
    window.clearTimeout(timer)
    timer = undefined
    play.setAttribute('aria-pressed', 'false')
    list.classList.remove('is-playing')
  }

  const show = (next: number, publish = true) => {
    stories = wrappedStories(year, imperial())
    index = (next + stories.length) % stories.length
    const story = stories[index]
    if (publish && standalone) history.replaceState(history.state, '', hash())
    invert.setAttribute('aria-pressed', String(!dark))
    sharing.reset()
    phase = 0
    canvas.setAttribute(
      'aria-label',
      [
        year.year,
        story.label,
        story.value,
        story.headline.replace(/\.$/, ''),
        ...story.facts.map(([label, value]) => label + ': ' + value),
      ]
        .filter(Boolean)
        .join('. '),
    )
    paint()
    render(
      <>
        <div class="tri-wrap-range">
          {stamp(year.first)} – {stamp(year.last)} · {year.year}
        </div>
        <p>
          {story.caption}{' '}
          {story.link && (
            <a class="internal" href={triathlonHostLinkUrl(story.link.href, location.href)}>
              {story.link.text} ↗
            </a>
          )}
        </p>
      </>,
      intro,
    )
    render(
      <>
        {stories.map(({ id, label }, i) => (
          <button
            key={id}
            type="button"
            aria-current={index === i ? 'step' : undefined}
            data-wrap-story={id}
            onClick={event => {
              choose(i)
              // The chapter list follows the print on narrow screens.
              if (event.detail && pane.scrollTop > 0) {
                pane.scrollTop = 0
                play.focus({ preventScroll: true })
              }
            }}
          >
            {label}
          </button>
        ))}
      </>,
      list,
    )
  }
  const choose = (next: number) => {
    pause()
    show(next)
  }
  const groups = Map.groupBy(editions, item => item.year)
  const picker = buildSelect({
    id: 'wrapped-periods',
    label: 'period',
    floating: true,
    selected: year,
    groups: Array.from(groups, ([key, periods]) => ({
      label: groups.size > 1 ? String(key) : undefined,
      options: periods.map(value => ({
        value,
        label: value.month ? stamp(value.first).split(' ')[0] : String(key),
      })),
    })),
    onSelect(value) {
      const current = stories[index].id
      year = value
      const next = wrappedStories(year, imperial()).findIndex(story => story.id === current)
      choose(Math.max(0, next))
    },
  })
  edition.replaceChildren(picker.element)
  signal.addEventListener('abort', picker.mount(), { once: true })
  edition.addEventListener('focusin', pause, { signal })
  const advance = () => {
    if (pane.hidden || pane.closest('[aria-hidden="true"]') || index === stories.length - 1)
      return pause()
    show(index + 1)
    timer = window.setTimeout(advance, dwell)
  }
  play.addEventListener(
    'click',
    () => {
      if (timer !== undefined) return pause()
      if (index === stories.length - 1) show(0)
      play.setAttribute('aria-pressed', 'true')
      list.style.setProperty('--wrap-dwell', dwell + 'ms')
      list.classList.add('is-playing')
      timer = window.setTimeout(advance, dwell)
    },
    { signal },
  )
  pane
    .querySelector('[data-wrap-prev]')
    ?.addEventListener('click', () => choose(index - 1), { signal })
  pane
    .querySelector('[data-wrap-next]')
    ?.addEventListener('click', () => choose(index + 1), { signal })
  invert.addEventListener(
    'click',
    () => {
      dark = !dark
      choose(index)
    },
    { signal },
  )
  pane.addEventListener(
    'keydown',
    event => {
      if (
        event.defaultPrevented ||
        (event.target instanceof Node && edition.contains(event.target)) ||
        event.altKey ||
        event.ctrlKey ||
        event.metaKey ||
        event.shiftKey ||
        event.target instanceof HTMLInputElement
      )
        return
      const key = event.key
      if (key !== 'ArrowRight' && key !== 'ArrowLeft' && key !== 'Home' && key !== 'End') return
      event.preventDefault()
      choose(
        key === 'Home'
          ? 0
          : key === 'End'
            ? stories.length - 1
            : index + (key === 'ArrowRight' ? 1 : -1),
      )
      if (list.contains(document.activeElement))
        list.querySelector<HTMLButtonElement>('[aria-current]')?.focus()
    },
    { signal },
  )
  let start: PointerEvent | undefined
  canvas.addEventListener(
    'pointerdown',
    event => {
      if (!event.isPrimary || event.button !== 0) return
      canvas.setPointerCapture(event.pointerId)
      start = event
    },
    { signal },
  )
  canvas.addEventListener(
    'pointerup',
    event => {
      if (start?.pointerId !== event.pointerId) return
      const dx = event.clientX - start.clientX
      const dy = event.clientY - start.clientY
      start = undefined
      if (Math.abs(dx) > Math.max(34, Math.abs(dy))) choose(index + (dx < 0 ? 1 : -1))
    },
    { signal },
  )

  const sharing = setupWrappedShare(pane, () => {
    pause()
    const story = stories[index]
    return {
      canvas,
      title: `triathlon wrapped · ${periodId(year)} · ${story.label}`,
      text: [story.value + '.', story.headline, story.caption].filter(Boolean).join(' '),
      drawClip: target => printWrapped(canvas, year, stories, index, dark, target),
      filename: `triathlon-${periodId(year)}-${story.id}.png`,
      url: triathlonHostUrl('/fun' + hash()),
    }
  })
  window.addEventListener(
    'tri:unit',
    () => {
      sharedUnit = undefined
      if (!pane.hidden) choose(index)
    },
    { signal },
  )
  document.addEventListener(
    'visibilitychange',
    () => {
      if (document.hidden) pause()
      syncMotion()
    },
    { signal },
  )
  const leave = () => {
    pause()
    sharing.reset()
    cancelAnimationFrame(frame)
  }
  const observer =
    dialog &&
    new MutationObserver(() => {
      if (dialog.getAttribute('aria-hidden') === 'true') leave()
      else syncMotion()
    })
  if (dialog) observer?.observe(dialog, { attributes: true, attributeFilter: ['aria-hidden'] })
  return {
    imperial,
    restoreUnits() {
      if (pane.hidden || sharedUnit === undefined) return false
      sharedUnit = undefined
      choose(index)
      return true
    },
    open(fragment?: string) {
      pause()
      if (fragment) {
        const [, selected, key, palette, unit] = fragment.split('-')
        const requested = unit === 'mi' || unit === 'km' ? unit === 'mi' : undefined
        sharedUnit = requested !== siteImperial() ? requested : undefined
        year = editions.find(item => periodId(item) === selected) ?? editions[0]
        picker.setSelected(year)
        index = Math.max(
          0,
          wrappedStories(year, imperial()).findIndex(
            story => story.id === (key === 'receipt' ? 'week' : key),
          ),
        )
        dark = palette !== 'paper'
      }
      show(index, false)
      if (document.fonts.status === 'loading')
        void document.fonts.ready.then(() => {
          if (!signal.aborted && !pane.hidden) paint()
        })
      return hash()
    },
    pause: leave,
    destroy() {
      leave()
      visibility.disconnect()
      events.abort()
      observer?.disconnect()
      sharing.destroy()
      render(null, list)
      render(null, intro)
      edition.replaceChildren()
    },
  }
}
