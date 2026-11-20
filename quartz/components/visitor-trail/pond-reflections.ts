import { pondSquash, type PondMirror, type PondWater } from './pond-water-layers'

// The trees on the pond's far bank, ready to stand upside down in the water. Rippled water merges
// a crown's leaves, so a mirror is two flat shapes on the pond's art pixels: the crown's whole
// outline while the season shows any leaf, and the wood below it or a bare tree's limbs. The water
// shows each shape in one tone, so the mean colour of the leaves and of the wood across the bank
// comes back with the shapes. Wind does not move a mirror; it reads the tree at rest.
type Colour = [number, number, number]
export type ShoreMirrors = { mirrors: PondMirror[]; leaf: Colour | null; wood: Colour | null }

export function shoreMirrors(
  scene: HTMLElement,
  water: PondWater,
  left: number,
  top: number,
): ShoreMirrors {
  const document = scene.ownerDocument
  const view = document.defaultView
  const { nx, ny, step } = water
  // A mirror is shorter than its tree, so the water has room for this many rows of a tree.
  const rows = Math.ceil(ny / pondSquash)
  const width = nx * step
  const height = rows * step
  const layer = (wide: number, tall: number) => {
    const canvas = document.createElement('canvas')
    canvas.width = wide
    canvas.height = tall
    return canvas.getContext('2d', { willReadFrequently: true })
  }
  // Wood in red, then the crown in green over it.
  const mask = layer(width, height)
  const probe = layer(1, 1)
  const result: ShoreMirrors = { mirrors: [], leaf: null, wood: null }
  if (!view || !mask || !probe) return result
  const shown = new Map<Element, boolean>()
  const visible = (element: Element) => {
    let known = shown.get(element)
    if (known === undefined) {
      known = view.getComputedStyle(element).display !== 'none'
      shown.set(element, known)
    }
    return known
  }
  // Red, green, blue and a weight, for leaves and for wood. A path's length counts its cells.
  const sums = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ]
  for (const tree of scene.querySelectorAll<SVGGElement>('[data-tree-id^="tree-shore-"]')) {
    const foot = Math.round((Number(tree.dataset.groundY) - top) / step)
    const x = Math.round(Number(tree.dataset.groundX) - left)
    if (!(foot < ny) || !Number.isFinite(x)) continue
    mask.resetTransform()
    mask.clearRect(0, 0, width, height)
    // Draws a path with the tree's foot on the bottom edge of the canvas.
    const fill = (path: SVGPathElement, style: string) => {
      let place = new view.DOMMatrix()
      for (let element: Element = path; element !== tree; element = element.parentElement!) {
        const list = (element as SVGGraphicsElement).transform.baseVal
        let own = new view.DOMMatrix()
        for (let index = 0; index < list.numberOfItems; index++)
          own = own.multiply(list.getItem(index).matrix)
        place = own.multiply(place)
      }
      mask.setTransform(new view.DOMMatrix([1, 0, 0, 1, x, height]).multiply(place))
      mask.fillStyle = style
      mask.fill(new view.Path2D(path.getAttribute('d') ?? ''))
    }
    // The paths the season shows, with their colours added to a sum.
    const seen = (selector: string, sum: number[]) =>
      [...tree.querySelectorAll<SVGPathElement>(selector)].filter(path => {
        const weight = path.getAttribute('d')?.length
        const style = view.getComputedStyle(path)
        if (!weight || style.fill === 'none' || Number(style.opacity) < 0.5) return false
        for (let element: Element = path; element !== tree; element = element.parentElement!)
          if (!visible(element)) return false
        probe.clearRect(0, 0, 1, 1)
        probe.fillStyle = style.fill
        probe.fillRect(0, 0, 1, 1)
        const [red, green, blue] = probe.getImageData(0, 0, 1, 1).data
        sum[0] += red * weight
        sum[1] += green * weight
        sum[2] += blue * weight
        sum[3] += weight
        return true
      })
    const motion = '.trail-tree-motion'
    for (const path of seen(`${motion} .trail-tree-trunk, ${motion} .trail-tree-bark`, sums[1]))
      fill(path, '#f00')
    const leaves = seen('.trail-tree-canopy path:not(.trail-tree-snow)', sums[0])
    const outline = tree.querySelector<SVGPathElement>('.trail-tree-hollow')
    for (const path of leaves.length && outline ? [outline] : leaves) fill(path, '#0f0')
    const { data } = mask.getImageData(0, 0, width, height)
    const tone = new Uint8Array(nx * rows)
    let from = nx
    let to = 0
    for (let row = 0; row < rows; row++)
      for (let ax = 0; ax < nx; ax++) {
        let crown = 0
        let wood = 0
        for (let y = height - (row + 1) * step; y < height - row * step; y++)
          for (
            let at = (y * width + ax * step) * 4;
            at < (y * width + (ax + 1) * step) * 4;
            at += 4
          )
            if (data[at + 1] >= 128) crown++
            else if (data[at] >= 128) wood++
        const kind = crown * 2 >= step * step ? 1 : wood * 2 >= step * step ? 2 : 0
        if (!kind) continue
        tone[row * nx + ax] = kind
        from = Math.min(from, ax)
        to = Math.max(to, ax + 1)
      }
    if (to > from) result.mirrors.push({ foot, from, to, tone })
  }
  const mean = ([red, green, blue, weight]: number[]): Colour | null =>
    weight ? [red / weight, green / weight, blue / weight] : null
  result.leaf = mean(sums[0])
  result.wood = mean(sums[1])
  return result
}
