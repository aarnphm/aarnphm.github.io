import type { SplatGrid } from '../../util/splat'

// A density layer draws on a canvas that holds one pixel for each cell of its grid. The layer is
// scaled by the cell and the compositor takes the canvas as a surface; `repaint` tells it that the
// pixels changed.
export function cellCanvas(layer: SVGGElement, grid: SplatGrid, className: string) {
  const document = layer.ownerDocument
  const { cell, gx, gy, w, h } = grid
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  canvas.className = className
  const context = canvas.getContext('2d')
  if (!context) return null
  layer.setAttribute('transform', `scale(${cell})`)
  const frame = document.createElementNS('http://www.w3.org/2000/svg', 'foreignObject')
  frame.setAttribute('x', String(gx))
  frame.setAttribute('y', String(gy))
  frame.setAttribute('width', String(w))
  frame.setAttribute('height', String(h))
  frame.append(canvas)
  layer.replaceChildren(frame)
  const image = new ImageData(w, h)
  return {
    frame,
    image,
    repaint() {
      context.putImageData(image, 0, 0)
      frame.dispatchEvent(new Event('trail:canopy-paint', { bubbles: true }))
    },
  }
}
export type CellCanvas = NonNullable<ReturnType<typeof cellCanvas>>

// Reads the colour a class resolves to in the scene, as red, green and blue from 0 to 255.
export function toneProbe(scene: HTMLElement, className: string) {
  const document = scene.ownerDocument
  const sample = document.createElement('span')
  sample.hidden = true
  sample.className = className
  scene.append(sample)
  const probe = document.createElement('canvas')
  probe.width = probe.height = 1
  const context = probe.getContext('2d', { willReadFrequently: true })
  return () => {
    const view = document.defaultView
    if (!context || !view) return null
    context.fillStyle = view.getComputedStyle(sample).color
    context.clearRect(0, 0, 1, 1)
    context.fillRect(0, 0, 1, 1)
    return context.getImageData(0, 0, 1, 1).data
  }
}
