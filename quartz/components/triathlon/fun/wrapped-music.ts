import type { WrappedStory } from './wrapped-stories'

const tracks = {
  year: { file: 'blood-red', title: 'future.666 & 6XL · BLOOD RED' },
  swim: { file: 'dub-chain', title: 'Cirkle · Dub Chain' },
  bike: { file: 'gateaway', title: 'Luigi Madonna · GateAway' },
  run: { file: 'capture', title: 'KUSS · Capture' },
  power: { file: 'excessive', title: 'Klaps (BE) · Excessive' },
  pace: { file: 'mephisto', title: 'Phil Berg · Mephisto' },
  ftp: { file: 'ce-soir', title: 'Simone Zino · Ce Soir' },
  places: { file: 'the-world-we-knew', title: 'Toobris · The World We Knew' },
  prs: { file: 'wild', title: 'Amelie Lens · Wild' },
  park: { file: 'headspin', title: 'Sera J · Headspin' },
  mix: { file: 'sonic-surge', title: 'Cirkle · Sonic Surge' },
  streak: { file: 'sticky-ground', title: 'Rill · Sticky Ground' },
  peak: { file: 'inferno', title: 'Yan Cook · Inferno' },
  week: { file: 'y-axis', title: 'Phil Berg · Y-Axis' },
  words: { file: 'cyber-love', title: 'Simone Zino · Cyber Love' },
  topics: { file: 'wormhole', title: 'MAURER & Voicex · Wormhole' },
  notes: { file: 'zawyeh', title: 'Toobris · Zawyeh' },
  burst: { file: 'breakdown', title: 'I Hate Models · Intergalactic Emotional Breakdown' },
} satisfies Record<WrappedStory['id'], { file: string; title: string }>

export const fadeSeconds = 0.85

export function setupWrappedMusic(
  pane: HTMLElement,
  music: HTMLButtonElement,
  signal: AbortSignal,
) {
  let context: AudioContext | undefined
  function channel() {
    const audio = new Audio()
    audio.loop = true
    audio.preload = 'none'
    pane.append(audio)
    let gain: GainNode | undefined
    const level = (value: number, seconds = 0) => {
      context ??= new AudioContext()
      if (!gain) {
        gain = context.createGain()
        context.createMediaElementSource(audio).connect(gain).connect(context.destination)
      }
      const now = context.currentTime
      const volume = gain.gain
      const from = volume.value
      volume.cancelScheduledValues(now)
      volume.setValueAtTime(seconds ? from : value, now)
      if (seconds) volume.linearRampToValueAtTime(value, now + seconds)
    }
    return { audio, level, volume: () => gain?.gain.value ?? 0 }
  }
  let current = channel()
  let outgoing = channel()
  current.audio.toggleAttribute('data-wrap-audio', true)
  let track = tracks.year
  let cleanup: number | undefined
  let revision = 0
  const label = (failed = false) => {
    const action = failed ? 'retry music' : current.audio.paused ? 'play music' : 'pause music'
    music.title = action + ': ' + track.title
    music.setAttribute('aria-label', music.title)
    music.toggleAttribute('data-playing', !current.audio.paused)
  }
  const pause = () => {
    ++revision
    window.clearTimeout(cleanup)
    outgoing.audio.pause()
    current.audio.pause()
    label()
  }
  const play = async () => {
    const request = ++revision
    const { audio } = current
    try {
      current.level(0)
      if (!audio.src || audio.error) audio.src = '/static/triathlon/wrapped/' + track.file + '.mp3'
      await Promise.all([context?.resume(), audio.play()])
      if (request !== revision || audio.paused) return
      // Hold the previous song until the replacement is actually playing.
      current.level(1, fadeSeconds)
      if (!outgoing.audio.paused) {
        outgoing.level(0, fadeSeconds)
        cleanup = window.setTimeout(() => outgoing.audio.pause(), fadeSeconds * 1000)
      }
    } catch {
      if (request !== revision) return
      pause()
      label(true)
    }
  }
  label()
  music.addEventListener('click', () => (current.audio.paused ? void play() : pause()), { signal })
  for (const { audio } of [current, outgoing]) {
    const sync = () => {
      if (audio === current.audio) label(!!audio.error)
    }
    audio.addEventListener('play', sync, { signal })
    audio.addEventListener('pause', sync, { signal })
    audio.addEventListener(
      'error',
      () => {
        if (audio !== current.audio) return
        pause()
        label(true)
      },
      { signal },
    )
  }
  signal.addEventListener(
    'abort',
    () => {
      pause()
      for (const { audio } of [current, outgoing]) {
        audio.removeAttribute('src')
        audio.load()
        audio.remove()
      }
      void context?.close()
    },
    { once: true },
  )
  return {
    get audio() {
      return current.audio
    },
    play,
    pause,
    fadeOut() {
      if (current.audio.paused) return pause()
      ++revision
      window.clearTimeout(cleanup)
      current.level(0, fadeSeconds)
      if (!outgoing.audio.paused) outgoing.level(0, fadeSeconds)
      cleanup = window.setTimeout(pause, fadeSeconds * 1000)
    },
    select(id: WrappedStory['id']) {
      if (track === tracks[id]) return
      const playing = !current.audio.paused
      ++revision
      window.clearTimeout(cleanup)
      // On rapid skips keep the louder side, reusing the other player for the new card.
      if (playing && (outgoing.audio.paused || current.volume() >= outgoing.volume())) {
        current.audio.removeAttribute('data-wrap-audio')
        ;[current, outgoing] = [outgoing, current]
        current.audio.toggleAttribute('data-wrap-audio', true)
      }
      current.audio.pause()
      current.audio.removeAttribute('src')
      current.audio.load()
      track = tracks[id]
      if (playing) {
        outgoing.level(1)
        void play()
      }
      label()
    },
  }
}
