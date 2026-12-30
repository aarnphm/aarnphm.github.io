import { render } from 'preact'
import type { WrappedYear } from '../../../util/triathlon-wrapped'
import { triathlonHostLinkUrl, triathlonHostUrl } from '../../../util/triathlon-host'
import { buildSelect } from '../../controls/select'
import { initialGear, outerRing, rearCogs } from './wrapped-drive'
import { setupWrappedMusic } from './wrapped-music'
import { loadPaint } from './wrapped-paint'
import { paperFiles } from './wrapped-paper'
import {
  printWrapped,
  wrappedCardMs,
  wrappedFps,
  wrappedLoopMs,
  wrappedPeriod,
  type WrappedLook,
} from './wrapped-print'
import { Props, sheetsReady } from './wrapped-props'
import { setupWrappedShare } from './wrapped-share'
import { stamp, wrappedStories } from './wrapped-stories'
import { sweep } from './wrapped-sweep'

const shiftMs = 180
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
  const music = pane?.querySelector<HTMLButtonElement>('[data-wrap-music]')
  const motion = pane?.querySelector<HTMLButtonElement>('[data-wrap-motion]')
  const invert = pane?.querySelector<HTMLButtonElement>('[data-wrap-invert]')
  const brush = pane?.querySelector<HTMLButtonElement>('[data-wrap-paint]')
  const desk = pane?.querySelector<HTMLElement>('.tri-wrap-props')
  const shifter = pane?.querySelector<HTMLElement>('.tri-wrap-gears')
  const up = shifter?.querySelector<HTMLButtonElement>('[data-shift-up]')
  const down = shifter?.querySelector<HTMLButtonElement>('[data-shift-down]')
  const ratio = shifter?.querySelector('[data-gear]')
  if (!pane || !source || !canvas || !intro || !list || !edition || !play || !motion || !invert)
    return null

  const editions: WrappedYear[] = JSON.parse(source.textContent ?? '[]')
  if (!editions.length || !music) return null
  const events = new AbortController()
  const { signal } = events
  // Opening someone else's poster must never persist their units for the reader.
  let sharedUnit: boolean | undefined
  const imperial = () => sharedUnit ?? siteImperial()
  let year = editions[0]
  const soundtrack = setupWrappedMusic(pane, music, signal)
  let stories = wrappedStories(year, imperial())
  let index = 0
  let dark = true
  // A whole sheet of painted paper. It covers both printed editions, so invert rests meanwhile.
  let painted = false
  const look = (): WrappedLook => (painted ? 'paint' : dark ? 'ink' : 'paper')
  // Both cycling posters share a chosen cog. Until then the bike rests on the 27 and
  // power opens on the 11, its five-second sprint.
  let picked: number | undefined
  let gear = initialGear
  let position = gear
  const cycling = () => stories[index].id === 'bike' || stories[index].id === 'power'
  const restingGear = () => (stories[index].id === 'power' ? 0 : initialGear)
  const read = () => wrappedStories(year, imperial(), picked)
  let timer: number | undefined
  const hash = () => {
    const rear = cycling() && gear !== restingGear() ? '-' + rearCogs[gear] : ''
    return `#wrapped-${periodId(year)}-${stories[index].id}-${look()}-${imperial() ? 'mi' : 'km'}${rear}`
  }
  const updateGears = () => {
    if (!shifter || !up || !down || !ratio) return
    shifter.hidden = !cycling()
    ratio.textContent = `${outerRing} × ${rearCogs[gear]}`
    const focused = document.activeElement
    up.disabled = gear === 0
    down.disabled = gear === rearCogs.length - 1
    if (focused === up && up.disabled) down.focus({ preventScroll: true })
    if (focused === down && down.disabled) up.focus({ preventScroll: true })
  }
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const dialog = pane.closest('.tri-fun-panel')
  let visible = false
  let animate = !reduced.matches
  let frame = 0
  let phase = 0
  let draw: ((phase: number, gear: number) => void) | undefined
  const settle = () => {
    if (position === gear) return
    position = gear
    draw?.(phase, gear)
  }
  const syncMotion = () => {
    if (signal.aborted) return
    cancelAnimationFrame(frame)
    motion.toggleAttribute('data-paused', !animate)
    motion.title = animate ? 'pause animation' : 'resume animation'
    motion.setAttribute('aria-label', motion.title)
    if (!animate) settle()
    if (
      !visible ||
      !animate ||
      document.hidden ||
      pane.hidden ||
      dialog?.getAttribute('aria-hidden') === 'true'
    )
      return
    let previous = performance.now()
    const start = previous - phase * wrappedLoopMs
    let last = -1
    const step = (now: number) => {
      const t = Math.max(0, now - start)
      const tick = Math.floor((t * wrappedFps) / 1000)
      if (tick !== last) {
        last = tick
        phase = t / wrappedLoopMs
        // Walk through the intervening cogs even on a held key or a quick reversal.
        const distance = Math.max(0, now - previous) / shiftMs
        position = Math.max(position - distance, Math.min(position + distance, gear))
        previous = now
        draw?.(phase, position)
      }
      frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
  }
  const paint = () => {
    draw = printWrapped(canvas, year, stories, index, look())
    position = gear
    draw(phase, gear)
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

  const describe = () => {
    const story = stories[index]
    canvas.setAttribute(
      'aria-label',
      [
        story.label,
        wrappedPeriod(year),
        story.value,
        story.headline.replace(/\.$/, ''),
        ...story.facts.map(([label, value]) => label + ': ' + value),
      ]
        .filter(Boolean)
        .join('. '),
    )
    render(
      <>
        <div class="tri-wrap-range">
          {(story.range ?? [year.first, year.last]).map(stamp).join(' – ')} · {year.year}
        </div>
        <p>{story.caption}</p>
        {story.link && (
          <a class="internal" href={triathlonHostLinkUrl(story.link.href, location.href)}>
            {story.link.text} ↗
          </a>
        )}
      </>,
      intro,
    )
  }
  const show = (next: number, publish = true) => {
    stories = read()
    index = (next + stories.length) % stories.length
    soundtrack.select(stories[index].id)
    gear = picked ?? restingGear()
    updateGears()
    if (publish && standalone) history.replaceState(history.state, '', hash())
    invert.setAttribute('aria-pressed', String(!painted && !dark))
    invert.disabled = painted
    brush?.setAttribute('aria-pressed', String(painted))
    pane.toggleAttribute('data-painted', painted)
    if (desk) render(painted ? <Props story={stories[index].id} /> : null, desk)
    sharing.reset()
    phase = 0
    paint()
    describe()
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
  // Stepping by hand keeps auto running and gives the new poster its full time.
  const choose = (next: number) => {
    const { id } = stories[index]
    show(next)
    if (timer !== undefined && stories[index].id !== id) startCard()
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
  const stopAuto = () => {
    pause()
    soundtrack.pause()
  }
  const startCard = () => {
    window.clearTimeout(timer)
    timer = window.setTimeout(advance, wrappedCardMs)
  }
  const advance = () => {
    if (pane.hidden || pane.closest('[aria-hidden="true"]')) return stopAuto()
    if (index === stories.length - 1) {
      pause()
      soundtrack.fadeOut()
      return
    }
    choose(index + 1)
  }
  play.addEventListener(
    'click',
    () => {
      if (timer !== undefined) return stopAuto()
      if (index === stories.length - 1) show(0)
      if (soundtrack.audio.paused) void soundtrack.play()
      play.setAttribute('aria-pressed', 'true')
      list.style.setProperty('--wrap-dwell', wrappedCardMs + 'ms')
      list.classList.add('is-playing')
      startCard()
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
  brush?.addEventListener(
    'click',
    async () => {
      const next = (painted = !painted)
      brush.setAttribute('aria-pressed', String(next))
      // Change the card and the room around it in one go.
      if (next) await Promise.all([loadPaint(paperFiles), sheetsReady(stories[index].id)])
      const current = () => !signal.aborted && painted === next
      if (current()) sweep(brush, pane, next, () => current() && choose(index))
    },
    { signal },
  )
  const shift = (delta: number) => {
    if (!cycling() || rearCogs[gear + delta] === undefined) return
    sharing.reset()
    picked = gear += delta
    updateGears()
    if (standalone) history.replaceState(history.state, '', hash())
    if (stories[index].id === 'power') {
      // Set the new type now. The chain keeps its place and walks to the cog.
      stories = read()
      draw = printWrapped(canvas, year, stories, index, look())
      draw(phase, position)
      describe()
    }
    if (!animate || !visible) settle()
  }
  up?.addEventListener('click', () => shift(-1), { signal })
  down?.addEventListener('click', () => shift(1), { signal })
  const turn = (next: number) => {
    const focusChapter =
      list.contains(document.activeElement) || shifter?.contains(document.activeElement)
    choose(next)
    if (focusChapter) list.querySelector<HTMLButtonElement>('[aria-current]')?.focus()
  }
  // Focus usually sits outside the pane, and the site scrolls on these keys. Capture them first.
  const steps: Record<string, number | undefined> = { j: 1, l: 1, k: -1, h: -1 }
  document.addEventListener(
    'keydown',
    event => {
      const step = steps[event.key]
      if (
        !step ||
        event.defaultPrevented ||
        event.isComposing ||
        event.altKey ||
        event.ctrlKey ||
        event.metaKey ||
        pane.hidden ||
        pane.closest('[aria-hidden="true"]') ||
        document.querySelector('.link-hint-marker, #palette-container.active')
      )
        return
      const target = event.target instanceof Element ? event.target : null
      if (
        (target && edition.contains(target)) ||
        target?.closest('input, textarea, select, [contenteditable], .search-container')
      )
        return
      event.preventDefault()
      turn(index + step)
      // Narrow panes scroll. Bring the new poster back into view.
      pane.scrollTop = 0
    },
    { signal, capture: true },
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
      if (cycling() && (key === 'ArrowUp' || key === 'ArrowDown')) {
        event.preventDefault()
        shift(key === 'ArrowUp' ? -1 : 1)
        return
      }
      if (key !== 'ArrowRight' && key !== 'ArrowLeft' && key !== 'Home' && key !== 'End') return
      event.preventDefault()
      turn(
        key === 'Home'
          ? 0
          : key === 'End'
            ? stories.length - 1
            : index + (key === 'ArrowRight' ? 1 : -1),
      )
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
    const audio = soundtrack.audio
    const selected = gear
    settle()
    const story = stories[index]
    return {
      canvas,
      music:
        audio.paused || !audio.currentSrc
          ? undefined
          : { url: audio.currentSrc, offset: audio.currentTime },
      title: `triathlon wrapped · ${periodId(year)} · ${story.label}`,
      text: [story.value + '.', story.headline, story.caption].filter(Boolean).join(' '),
      drawClip: target => {
        const clip = printWrapped(canvas, year, stories, index, look(), target)
        return phase => clip(phase, selected)
      },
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
      if (document.hidden) {
        pause()
        soundtrack.pause()
      }
      syncMotion()
    },
    { signal },
  )
  const leave = () => {
    soundtrack.pause()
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
        const [, selected, key, palette, unit, teeth] = fragment.split('-')
        const requested = unit === 'mi' || unit === 'km' ? unit === 'mi' : undefined
        sharedUnit = requested !== siteImperial() ? requested : undefined
        year = editions.find(item => periodId(item) === selected) ?? editions[0]
        picker.setSelected(year)
        stories = wrappedStories(year, imperial())
        index = Math.max(
          0,
          stories.findIndex(story => story.id === (key === 'receipt' ? 'week' : key)),
        )
        dark = palette !== 'paper'
        painted = palette === 'paint'
        const requestedGear = rearCogs.indexOf(Number(teeth))
        picked = cycling() && requestedGear >= 0 ? requestedGear : undefined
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
      if (desk) render(null, desk)
      edition.replaceChildren()
    },
  }
}
