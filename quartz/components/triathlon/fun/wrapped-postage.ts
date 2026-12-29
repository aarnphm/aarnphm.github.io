import type { WrappedPlace } from '../../../util/triathlon-wrapped-places'
import type { WrappedPalette } from './wrapped-art'
import { stamp } from './wrapped-stories'

type Pen = CanvasRenderingContext2D
const turn = 2 * Math.PI

// A small landscape inside the perforations. New locations get the hills print.
function scenery(ctx: Pen, name: string, c: WrappedPalette, phase: number) {
  const { paper, ink, swim, bike, run, accent } = c
  const fill = (d: string, color: string) => {
    ctx.fillStyle = color
    ctx.fill(new Path2D(d))
  }
  const disc = (x: number, y: number, r: number, color: string) => {
    ctx.beginPath()
    ctx.arc(x, y, r, 0, turn)
    ctx.fillStyle = color
    ctx.fill()
  }
  const angle = phase * turn
  const coast = name === 'Bridgetown'
  const city = name === 'Toronto'
  const sky = coast ? run : city ? swim : bike
  ctx.fillStyle = sky
  ctx.fillRect(0, 0, 280, 340)
  // Paper is black in the ink edition, so the suns take a sport colour in both.
  disc(city ? 76 : 185, 92, 50, coast ? accent : city ? bike : run)
  if (city) {
    // Skyline, tower and the low curve of the dome.
    for (const [i, h] of [50, 84, 61, 98, 78, 58, 0, 0, 74, 104, 82, 60, 76].entries()) {
      const x = i * 22
      ctx.fillStyle = ink
      ctx.fillRect(x, 241 - h, 20, h + 3)
      ctx.fillStyle = sky
      for (let j = 0; j < h - 14; j += 12) ctx.fillRect(x + 5, 249 - h + j, 10, 3)
    }
    fill('M146 241 L152 104 H158 L164 241Z M153 80 L155 14 L157 80Z', ink)
    fill('M134 92 Q136 104 146 106 H164 Q174 104 176 92Z M140 89 L145 79 H165 L170 89Z', ink)
    fill('M28 242 Q34 192 84 192 T140 242Z', ink)
    ctx.strokeStyle = sky
    ctx.lineWidth = 3
    ctx.stroke(new Path2D('M44 240 Q50 206 84 206 T124 240 M66 240 Q69 220 84 220 T102 240'))
  } else if (coast) {
    ctx.save()
    ctx.translate(48, 239)
    fill('M-8 0 Q28 -85 3 -153 L10 -153 Q39 -67 10 0Z', ink)
    ctx.translate(7, -143)
    for (const r of [-1.95, -1.1, -0.4, 0.4, 1.1, 1.9]) {
      ctx.save()
      ctx.rotate(r)
      fill('M0 0 Q50 -43 111 16 Q82 4 61 4 L55 -6 L54 4 L38 5 L31 -3 L31 6 Q12 7 0 0', ink)
      ctx.restore()
    }
    ctx.restore()
    ctx.save()
    // The boat rides the same wave as the water line under it.
    ctx.translate(202, 233 + 4 * Math.sin(202 / 19 - angle))
    ctx.rotate(0.05 * Math.cos(202 / 19 - angle))
    fill('M-58 0 H54 L41 13 H-47Z M-3 -9 H-47 L-3 -93Z M3 -9 V-75 L37 -9Z', ink)
    fill('M-8 -14 H-38 L-8 -74Z', paper)
    ctx.restore()
  } else {
    fill('M0 175 Q55 88 158 158 T300 131 L300 340 H0Z', swim)
    fill('M0 205 Q98 182 160 150 T300 164 V340 H0Z', ink)
    fill('M0 212 Q96 198 155 158 Q189 142 257 139 Q209 140 157 165 Q99 197 0 220Z', paper)
    for (let i = 0; i < 8; i++) {
      ctx.save()
      ctx.translate(19 + i * 34, 274 - 12 * Math.cos(i))
      const size = 0.6 + ((i * 7) % 5) / 6
      ctx.scale(size, size)
      fill(
        'M0 -103 L-16 -70 H-9 L-25 -45 H-16 L-30 -20 H-3 V0 H3 V-20 H30 L16 -45 H25 L9 -70 H16Z',
        i % 3 ? ink : paper,
      )
      ctx.restore()
    }
  }
  ctx.fillStyle = coast ? swim : ink
  ctx.fillRect(0, 241, 280, 99)
  for (let row = 0; row < 8; row++) {
    ctx.beginPath()
    const y = 243 + row * 14
    for (let x = -5; x <= 286; x += 4) {
      const wave = 4 * Math.sin(x / 19 - angle + row * 0.42)
      ctx.lineTo(x, y + wave)
    }
    ctx.lineWidth = row % 2 === 0 ? 5 : 2
    ctx.strokeStyle = row % 3 === 0 ? paper : sky
    ctx.stroke()
  }
}

export function drawPostage(
  ctx: Pen,
  places: WrappedPlace[],
  colors: WrappedPalette,
  phase: number,
  mono: string,
) {
  const shown = places.slice(0, 3)
  const scale = shown.length === 3 ? 0.9 : 1.24
  for (const [i, place] of shown.entries()) {
    const side = i - (shown.length - 1) / 2
    ctx.save()
    ctx.translate(540 + side * 356 * scale, 315 + Math.abs(side) * 34)
    ctx.rotate(side * 0.118)
    ctx.scale(scale, scale)
    ctx.translate(-140, -200)
    ctx.fillStyle = colors.ink
    ctx.fillRect(-21, -21, 322, 442)
    ctx.fillStyle = colors.paper
    ctx.beginPath()
    for (let j = 0; j < 2; j++) {
      for (let k = 0; k < 16; k++) {
        const x = 10 + k * 20 - 20
        const y = j === 0 ? -21 : 421
        ctx.moveTo(x + 6, y)
        ctx.arc(x, y, 6, 0, turn)
      }
      for (let k = 0; k < 22; k++) {
        const x = j === 0 ? -21 : 301
        const y = 10 + k * 20 - 20
        ctx.moveTo(x + 6, y)
        ctx.arc(x, y, 6, 0, turn)
      }
    }
    ctx.fill()
    ctx.save()
    ctx.beginPath()
    ctx.rect(0, 0, 280, 340)
    ctx.clip()
    scenery(ctx, place.name, colors, phase)
    ctx.restore()
    ctx.fillStyle = colors.paper
    ctx.font = '36px ' + mono
    ctx.textAlign = 'center'
    ctx.fillText(stamp(place.first).toUpperCase(), 140, 390)
    ctx.restore()
  }
}
