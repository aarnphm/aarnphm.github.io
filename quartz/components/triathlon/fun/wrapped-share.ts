import { fadeSeconds } from './wrapped-music'
import { wrappedCardMs, wrappedFps, wrappedLoopMs } from './wrapped-print'

interface WrappedPoster {
  canvas: HTMLCanvasElement
  title: string
  text: string
  url: string
  drawClip: (target: HTMLCanvasElement) => (phase: number) => void
  filename: string
  music?: { url: string; offset: number }
}

const pngType = 'image/png'

function audioMime() {
  if (typeof MediaRecorder === 'undefined' || typeof AudioContext === 'undefined') return
  return [
    'video/mp4;codecs=avc1.42002a,mp4a.40.2',
    'video/mp4;codecs=avc1,mp4a.40.2',
    'video/webm;codecs=vp9,opus',
    'video/webm;codecs=vp8,opus',
    'video/mp4',
    'video/webm',
  ].find(type => MediaRecorder.isTypeSupported(type))
}

function posterBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) =>
    canvas.toBlob(blob => (blob ? resolve(blob) : reject(new Error('empty poster'))), pngType),
  )
}

function shareData({ canvas, filename, title, text, url }: WrappedPoster): ShareData {
  const link = { title, text, url }
  if (!navigator.canShare?.({ files: [new File([], filename, { type: pngType })] })) return link

  // Native sharing needs the original tap on WebKit. Encode this one frame synchronously.
  const encoded = canvas.toDataURL(pngType).split(',')[1]
  const bytes = Uint8Array.from(atob(encoded), char => char.charCodeAt(0))
  const files = [new File([bytes], filename, { type: pngType })]
  const card = { ...link, files }
  if (navigator.canShare(card)) return card
  return navigator.canShare({ files }) ? { files } : link
}

function download(blob: Blob, filename: string) {
  const link = document.createElement('a')
  const url = URL.createObjectURL(blob)
  // Downloads can outlive this page; give the browser time to acquire the blob.
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000)
  link.href = url
  link.download = filename
  document.body.append(link)
  link.click()
  link.remove()
}

export function setupWrappedShare(root: HTMLElement, current: () => WrappedPoster) {
  const events = new AbortController()
  const { signal } = events
  const status = root.querySelector<HTMLElement>('[data-wrapped-status]')
  const button = (name: string) => root.querySelector<HTMLButtonElement>(`[data-wrapped-${name}]`)
  const share = button('share')
  const image = button('image')
  if (share) share.hidden = typeof navigator.share !== 'function'
  if (image)
    image.hidden =
      typeof ClipboardItem === 'undefined' ||
      typeof navigator.clipboard?.write !== 'function' ||
      (typeof ClipboardItem.supports === 'function' && !ClipboardItem.supports(pngType))

  let cancelClip: (() => void) | null = null
  let prepared: File | undefined
  let operation = 0
  const reset = () => {
    prepared = undefined
    cancelClip?.()
    ++operation
    status?.replaceChildren()
  }
  const start = () => {
    reset()
    const id = operation
    return (message: string, manualUrl?: string) => {
      if (signal.aborted || id !== operation || !status) return
      status.textContent = message
      if (!manualUrl) return
      const field = document.createElement('input')
      field.type = 'url'
      field.readOnly = true
      field.setAttribute('aria-label', 'link to this poster')
      field.value = manualUrl
      status.append(' ', field)
      field.focus({ preventScroll: true })
      field.select()
    }
  }

  share?.addEventListener(
    'click',
    async () => {
      const file = prepared
      const poster = current()
      if (!file && poster.music) return record(poster, true)
      const report = start()
      try {
        await navigator.share(file ? { files: [file] } : shareData(poster))
      } catch (error) {
        if (error instanceof DOMException && error.name === 'AbortError') return
        if (file) {
          download(file, file.name)
          return report('sharing unavailable. video download started')
        }
        report('sharing unavailable. copy this link:', poster.url)
      }
    },
    { signal },
  )

  button('copy')?.addEventListener(
    'click',
    async () => {
      const report = start()
      const { url } = current()
      try {
        await navigator.clipboard.writeText(url)
        report('link copied')
      } catch {
        report('copy this link:', url)
      }
    },
    { signal },
  )

  image?.addEventListener(
    'click',
    async () => {
      const report = start()
      const { canvas } = current()
      try {
        // Pass the promise to the clipboard immediately to preserve the tap in Safari.
        await navigator.clipboard.write([new ClipboardItem({ [pngType]: posterBlob(canvas) })])
        report('image copied')
      } catch {
        report('image copy unavailable. use save png.')
      }
    },
    { signal },
  )

  button('save')?.addEventListener(
    'click',
    async () => {
      const report = start()
      const { canvas, filename } = current()
      try {
        const blob = await posterBlob(canvas)
        if (signal.aborted) return
        download(blob, filename)
        report('png download started')
      } catch {
        report('could not save this poster')
      }
    },
    { signal },
  )
  const clip = button('clip')
  const mime =
    typeof MediaRecorder !== 'undefined' &&
    typeof HTMLCanvasElement.prototype.captureStream === 'function'
      ? [
          'video/mp4;codecs=avc1.42002a',
          'video/mp4;codecs=avc1',
          'video/mp4',
          'video/webm;codecs=vp9',
          'video/webm;codecs=vp8',
          'video/webm',
        ].find(type => MediaRecorder.isTypeSupported(type))
      : undefined
  document.addEventListener(
    'visibilitychange',
    () => {
      if (document.hidden) reset()
    },
    { signal },
  )
  window.addEventListener('pagehide', reset, { signal })
  if (clip) clip.hidden = !mime
  clip?.addEventListener('click', () => record(current(), false), { signal })

  async function record({ drawClip, filename, music }: WrappedPoster, forShare: boolean) {
    if (cancelClip) return
    const report = start()
    const format = music ? audioMime() : mime
    if (!clip || !format) return report('video unavailable. pause music to share a poster.')
    const controller = new AbortController()
    let context: AudioContext | undefined
    let startMusic: (() => void) | undefined
    const canvas = document.createElement('canvas')
    canvas.width = 1080
    canvas.height = 1350
    let stream: MediaStream | undefined
    let recorder: MediaRecorder | undefined
    let frame = 0
    const release = () => {
      controller.abort()
      cancelAnimationFrame(frame)
      if (context) void context.close()
      if (recorder) {
        recorder.onstop = recorder.ondataavailable = recorder.onerror = null
        if (recorder.state !== 'inactive') recorder.stop()
      }
      stream?.getTracks().forEach(track => track.stop())
      if (share) share.disabled = false
      clip.disabled = false
      cancelClip = null
    }
    const fail = () => {
      release()
      report('could not save video. use save png.')
    }
    try {
      clip.disabled = true
      if (share) share.disabled = true
      cancelClip = release
      const paint = drawClip(canvas)
      stream = canvas.captureStream(wrappedFps)
      if (music) {
        // Record a private copy at the tap position, even if playback pauses mid-export.
        report('preparing music…')
        context = new AudioContext()
        await context.resume()
        const response = await fetch(music.url, { signal: controller.signal })
        if (!response.ok) throw new Error('audio unavailable')
        const buffer = await context.decodeAudioData(await response.arrayBuffer())
        if (controller.signal.aborted) return
        const output = context.createMediaStreamDestination()
        const source = context.createBufferSource()
        source.buffer = buffer
        source.loop = true
        const envelope = context.createGain()
        source.connect(envelope).connect(output)
        startMusic = () => {
          const start = source.context.currentTime
          const end = start + wrappedCardMs / 1000
          envelope.gain.setValueAtTime(0, start)
          envelope.gain.linearRampToValueAtTime(1, start + fadeSeconds)
          envelope.gain.setValueAtTime(1, end - fadeSeconds)
          envelope.gain.linearRampToValueAtTime(0, end)
          source.start(start, music.offset)
          source.stop(end)
        }
        stream.addTrack(output.stream.getAudioTracks()[0])
      }
      recorder = new MediaRecorder(stream, { mimeType: format, videoBitsPerSecond: 6_000_000 })
      const type = recorder.mimeType || format
      const chunks: Blob[] = []
      recorder.ondataavailable = event => {
        if (event.data.size > 0) chunks.push(event.data)
      }
      recorder.onerror = fail
      recorder.onstop = () => {
        release()
        if (!chunks.length) return report('could not save video. use save png.')
        const ext = type.startsWith('video/mp4') ? '.mp4' : '.webm'
        const file = new File(chunks, filename.replace(/\.png$/i, ext), {
          type: type.split(';')[0],
        })
        // Encoding outlasts transient activation. A second tap opens the native sheet.
        if (forShare && navigator.canShare?.({ files: [file] })) {
          prepared = file
          return report('video ready. tap share again.')
        }
        download(file, file.name)
        report(
          forShare ? 'file sharing unavailable. video download started' : 'video download started',
        )
      }
      recorder.start()
      startMusic?.()
      paint(0)
      const began = performance.now()
      let lastFrame = 0
      const tick = (now: number) => {
        if (root.closest('[hidden]') || !clip.getClientRects().length) return reset()
        try {
          const elapsed = Math.max(0, now - began)
          if (elapsed >= wrappedCardMs) {
            paint(wrappedCardMs / wrappedLoopMs)
            recorder?.stop()
            return
          }
          const index = Math.floor((elapsed * wrappedFps) / 1000)
          if (index > lastFrame) {
            paint(elapsed / wrappedLoopMs)
            lastFrame = index
          }
          frame = requestAnimationFrame(tick)
        } catch {
          fail()
        }
      }
      frame = requestAnimationFrame(tick)
      report(`saving ${wrappedCardMs / 1000} seconds of animation${music ? ' with music' : ''}…`)
    } catch {
      if (!controller.signal.aborted) fail()
    }
  }
  return {
    reset,
    destroy() {
      reset()
      events.abort()
    },
  }
}
