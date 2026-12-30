import type { WrappedYear } from '../../../util/triathlon-wrapped'
import { drawWrappedArt, type WrappedPalette } from './wrapped-art'
import { drawStopwatch } from './wrapped-dials'
import { drawFtp } from './wrapped-ftp-art'
import { drawRacePace } from './wrapped-pace-art'
import { inks, isPainting, loadPaint, onPaper, paintingFiles, pencil } from './wrapped-paint'
import { ground, lay, lead, letter, markers, paints, paperFiles, streak } from './wrapped-paper'
import { drawPostage, postageFiles } from './wrapped-postage'
import { lampOver } from './wrapped-relief'
import { stamp, type WrappedStory } from './wrapped-stories'
import { drawBike, drawWatts } from './wrapped-watts-art'
import { drawWriting, isWriting } from './wrapped-writing-art'

export const wrappedCardMs = 30_000
export const wrappedLoopMs = 6000
export const wrappedFps = 30

/** Printed white on black, black on white, or painted on a torn sheet. */
export type WrappedLook = 'ink' | 'paper' | 'paint'

export const wrappedPeriod = (year: WrappedYear) =>
  year.month ? stamp(year.first).split(' ')[0] + ' ' + year.year : String(year.year)

// The latest print on each canvas, so late artwork never lands on a newer poster.
const current = new WeakMap<HTMLCanvasElement, (cycles: number, gear?: number) => void>()

// The poster itself is the export surface. Print colours follow the selected edition
// independently of whether the surrounding reader is currently in dark mode.
export function printWrapped(
  canvas: HTMLCanvasElement,
  year: WrappedYear,
  stories: WrappedStory[],
  index: number,
  look: WrappedLook,
  target = canvas,
) {
  const ctx = target.getContext('2d')
  if (!ctx) return () => {}
  const style = getComputedStyle(canvas)
  const token = (name: string) => style.getPropertyValue('--' + name).trim()
  const painted = look === 'paint'
  const reverse =
    (look === 'ink') !== (document.documentElement.getAttribute('saved-theme') === 'dark')
  const palette: WrappedPalette = {
    paper: token(reverse ? 'dark' : 'light'),
    ink: token(reverse ? 'light' : 'dark'),
    swim: token('tri-swim'),
    bike: token('tri-bike'),
    run: token('tri-run'),
    accent: token('tri-accent'),
    ...(painted ? inks : {}),
  }
  const story = stories[index]
  const title = token('bodyFont')
  const mono = token('codeFont')
  const { ink, paper } = palette
  const stripe = [palette.swim, palette.bike, palette.run]
  // The panel recolours itself around the paper, so ask the page what the desk looks like.
  const page = getComputedStyle(document.documentElement)
  const desk = target === canvas ? undefined : page.getPropertyValue('--light').trim()
  if (painted) onPaper.add(ctx)
  else onPaper.delete(ctx)

  const fit = (text: string, y: number, size: number, width: number, weight: number) => {
    ctx.textAlign = 'left'
    const tracking = -size * (weight === 500 ? 0.033 : 0.014)
    ctx.letterSpacing = tracking + 'px'
    ctx.font = `${weight} ${size}px ${title}`
    const factor = Math.min(1, width / ctx.measureText(text).width)
    ctx.font = `${weight} ${size * factor}px ${title}`
    ctx.letterSpacing = tracking * factor + 'px'
    if (painted) letter(ctx, text, 48, y, size * factor, size > 100 ? paints[story.id] : lead)
    else ctx.fillText(text, 48, y)
    ctx.letterSpacing = '0px'
  }
  const face = () => {
    if (painted) lay(ctx, 0, 1350)
    else {
      ctx.fillStyle = paper
      ctx.fillRect(0, 0, 1080, 1350)
    }
    const type = painted ? pencil : ink
    ctx.fillStyle = type
    ctx.textAlign = 'left'
    ctx.font = '37px ' + mono
    ctx.letterSpacing = '0px'
    ctx.fillText(story.label.toUpperCase(), 56, painted ? 88 : 77)
    fit(story.value, story.headline ? 224 : 257, 128, 966, 500)
    if (story.headline) fit(story.headline, 304, 52, 966, 400)

    const cell = 1002 / story.facts.length
    story.facts.forEach(([label, value], i) => {
      const x = 56 + i * cell
      if (painted) streak(ctx, (i % 3) as 0 | 1 | 2, x, 1097, cell - 34, 20, markers[i % 3])
      else {
        ctx.fillStyle = stripe[i % stripe.length]
        ctx.fillRect(x, 1093, cell - 34, 8)
      }
      ctx.fillStyle = type
      ctx.font = '37px ' + mono
      ctx.fillText(label, x, 1153, cell - 32)
      if (painted) {
        const size = 50
        ctx.font = `500 ${size}px ${title}`
        const factor = Math.min(1, (cell - 32) / ctx.measureText(value).width)
        ctx.font = `500 ${size * factor}px ${title}`
        letter(ctx, value, x, 1218, size * factor, lead)
      } else {
        ctx.font = '45px ' + mono
        ctx.fillText(value, x, 1216, cell - 32)
      }
    })
    ctx.fillStyle = type
    if (painted) streak(ctx, 1, 56, 1259, 968, 7, lead)
    else ctx.fillRect(56, 1258, 968, 2)
    ctx.fillStyle = type
    ctx.font = '37px ' + mono
    ctx.fillText('aarnphm/wrapped', 56, painted ? 1306 : 1314)
    ctx.textAlign = 'right'
    ctx.fillText(wrappedPeriod(year).toUpperCase(), 1024, painted ? 1306 : 1314)
    if (painted) ground(ctx, 0, 1350, desk)
  }
  face()

  // Only repaint the illustration. The same plates drive the live preview and the detached clip.
  // An exported clip has no pointer over it.
  const lamp = story.id === 'places' && target === canvas ? lampOver(canvas) : undefined
  let last: [cycles: number, gear?: number] | undefined
  const paint = (cycles: number, gear?: number) => {
    last = [cycles, gear]
    // The 13T and 19T pulleys don't finish whole turns in a six-second loop.
    // Keep their spoke positions continuous across live playback boundaries.
    const phase = cycles % 1
    ctx.save()
    ctx.translate(0, 362)
    ctx.beginPath()
    ctx.rect(0, 0, 1080, 645)
    ctx.clip()
    if (painted) lay(ctx, 362, 645)
    else {
      ctx.fillStyle = paper
      ctx.fillRect(0, 0, 1080, 645)
    }
    switch (story.id) {
      case 'ftp':
        drawFtp(ctx, story.ftp, phase, mono)
        break
      case 'pace':
        drawRacePace(ctx, story, phase, mono)
        break
      case 'bike':
        drawBike(ctx, palette, cycles, gear)
        break
      case 'power':
        drawWatts(ctx, palette, cycles, gear)
        break
      case 'places':
        drawPostage(ctx, year.places, palette, phase, mono, lamp)
        break
      case 'prs':
        drawStopwatch(ctx, story, phase, mono)
        break
      case 'words':
      case 'topics':
      case 'notes':
      case 'burst':
        if (year.writing) drawWriting(ctx, story.id, year.writing, phase, mono, title)
        break
      default:
        drawWrappedArt(ctx, story, year, phase, mono)
    }
    if (painted) ground(ctx, 362, 645, desk)
    ctx.restore()
  }
  current.set(target, paint)
  const files = ({ id }: WrappedStory) =>
    id === 'places'
      ? postageFiles(year.places)
      : isPainting(id) || isWriting(id)
        ? paintingFiles(id)
        : id === 'bike' || id === 'power'
          ? ['wrapped/sheet']
          : []
  const sheet = painted ? loadPaint(paperFiles) : undefined
  void Promise.all([sheet, loadPaint(files(story))]).then(() => {
    if (current.get(target) !== paint) return
    if (sheet) face()
    if (last) paint(...last)
    // Have the next picture ready before the page turns.
    const next = stories[index + 1]
    if (next) void loadPaint(files(next))
  })
  return paint
}
