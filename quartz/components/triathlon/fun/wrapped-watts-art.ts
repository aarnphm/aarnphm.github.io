import type { WrappedPalette } from './wrapped-art'
import { drive } from './wrapped-drive'
import { disc, part } from './wrapped-dura-ace'
import { press } from './wrapped-paint'

type Pen = CanvasRenderingContext2D

// The sheet is white in both editions, so the drawing is too.
const sheet = { paper: '#fbfaf6', ink: '#1c1c1f', bike: '#969795' }
const red = '#c30605'
const shade = '#7c0b09'
const edge = '#ff7560'
const glint = '#ffdbc6'

function frame(ctx: Pen, c: WrappedPalette) {
  // SN170, drive-side elevation. The seat tube follows the rear wheel cutout.
  part(
    ctx,
    'M201 -401L776 -489L830 -480L873 -348Q783 -329 688 -180L424 92Q400 110 372 93L251 59L251 21L333 33Q365 -5 311 -151Q293 -207 255 -252L221 -259Z M263 -359L690 -422Q724 -428 731 -399L742 -361Q752 -337 728 -311L449 -41Q442 -33 432 -33L384 -33Q378 -30 373 -44Q348 -156 289 -248Q272 -265 267 -296L258 -341Q256 -352 263 -359Z',
    red,
    c.paper,
    3,
  )
  part(ctx, 'M201 -401L768 -487L721 -474L214 -396Z', edge)
  part(ctx, 'M239 -403L505 -444L307 -411Z', glint)
  part(ctx, 'M209 -393L764 -481L764 -466L270 -380L257 -370Z', shade)
  part(ctx, 'M265 -360Q270 -373 299 -375L682 -422L444 -386Z', shade)
  part(ctx, 'M244 -359L275 -383L366 -397L310 -381Q284 -378 244 -359Z', edge)
  part(ctx, 'M208 -364L227 -282L276 -269L253 -351L246 -329Z', shade)
  part(ctx, 'M222 -291L278 -265L232 -248L222 -258Z', edge)
  part(ctx, 'M252 -258Q337 -170 354 -27Q306 -191 252 -258Z', shade)
  part(ctx, 'M286 -247Q326 -190 351 -119L330 -161Z', edge)
  part(ctx, 'M363 -38L381 -29L438 -29L714 -295L490 -56L436 -23L376 -25Z', edge)
  part(ctx, 'M348 3L357 -43L393 -38L374 -29Z', shade)
  part(ctx, 'M252 38L375 70L419 74L692 -199L688 -180L424 92Q400 110 372 93L251 59Z', shade)
  part(ctx, 'M422 83L688 -195L648 -146L487 22Z', edge)
  part(ctx, 'M481 -68L626 -211L554 -137Z', glint)
  part(ctx, 'M728 -309L749 -341L821 -357L805 -334Q766 -339 728 -309Z', shade)
  part(ctx, 'M252 23L336 38L352 24L347 42L275 31Z', edge)
  // Bayonet fork, crown seam and front thru-axle.
  part(
    ctx,
    'M774 -489L845 -482L899 -343Q886 -332 900 -303L1007 4Q1009 14 994 14H971Q961 13 955 -4L830 -304Q824 -319 803 -307L811 -340L859 -355L818 -468L782 -458Z',
    red,
    c.paper,
    3,
  )
  part(
    ctx,
    'M788 -485L842 -478L894 -344Q877 -325 896 -300L995 -2L861 -315L876 -348L829 -471Z',
    shade,
  )
  part(ctx, 'M841 -477L894 -346L851 -438Z M901 -290L1000 -3L992 -8Z', edge)
  part(ctx, 'M829 -313Q845 -323 863 -311L945 -84Z', shade)
  ctx.save()
  ctx.translate(982, 0)
  disc(ctx, 10, shade, edge, 1.6)
  disc(ctx, 6, c.paper)
  ctx.restore()
  for (const [x, y] of [
    [346, -117],
    [366, -56],
    [519, -100],
    [565, -145],
  ]) {
    ctx.save()
    ctx.translate(x, y)
    disc(ctx, 4, shade, edge, 1.4)
    disc(ctx, 2, c.paper)
    ctx.restore()
  }
}

function stays(ctx: Pen, c: WrappedPalette) {
  // Draw the drive-side stays in front of the cassette and its top span.
  part(
    ctx,
    'M-15 8Q-16 -36 9 -57L210 -245Q229 -261 223 -289L275 -275L286 -250Q261 -258 244 -242L41 -55Q14 -26 48 -20L278 24L280 64L36 18Q23 14 6 15Z',
    red,
  )
  part(
    ctx,
    'M-12 -8L1 -35L222 -240L272 -255L244 -244L37 -52Q26 -39 35 -25L42 -19L13 -22L3 -8Z',
    shade,
  )
  part(ctx, 'M9 -52L214 -242Q228 -259 224 -276L268 -265L218 -231Z', edge)
  part(ctx, 'M68 -105L217 -244L219 -240Z', glint)
  part(ctx, 'M3 -19L53 -16L277 27L279 32L27 -11Z', edge)
  part(ctx, 'M49 -14L207 17L172 12Z', glint)
  part(ctx, 'M-6 4Q1 -8 24 -3L280 45L280 67L31 16L2 14Z', shade)
  disc(ctx, 13, c.paper, shade, 2)
  disc(ctx, 9, c.ink)
  part(ctx, 'M-6 0L-3 -5.2H3L6 0L3 5.2H-3Z', c.paper)
}

function s5(
  ctx: Pen,
  c: WrappedPalette,
  phase: number,
  gear: number | undefined,
  x: number,
  y: number,
  scale: number,
) {
  const colors = { ...c, ...sheet }
  press(ctx, pen => {
    pen.save()
    pen.translate(x, y)
    pen.scale(scale, scale)
    pen.lineJoin = 'round'
    pen.lineCap = 'round'
    frame(pen, colors)
    drive(pen, colors, phase, gear)
    stays(pen, colors)
    pen.restore()
  })
}

export function drawBike(ctx: Pen, c: WrappedPalette, phase: number, gear?: number) {
  s5(ctx, c, phase, gear, 201, 198, 1.615)
}
export function drawWatts(ctx: Pen, c: WrappedPalette, phase: number, gear?: number) {
  s5(ctx, c, phase, gear, 205, 419, 0.73)
}
