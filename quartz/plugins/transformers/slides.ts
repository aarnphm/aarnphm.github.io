import type { Root } from 'hast'
import { headingRank } from 'hast-util-heading-rank'
import { toString as hastToString } from 'hast-util-to-string'
import { QuartzTransformerPlugin } from '../../types/plugin'

export type SlideSubsection = { id: string; title: string; level: number }

export type SlideSection = {
  type: 'intro' | 'section'
  id?: string
  title?: string
  level?: number
  startIndex: number
  endIndex: number // exclusive
  // headings nested under the slide heading, in document order
  subsections: SlideSubsection[]
}

export function slideSections({ children }: Root): SlideSection[] {
  const sections: SlideSection[] = []
  for (const [index, node] of children.entries()) {
    if (node.type !== 'element') continue
    const level = headingRank(node)
    if (!level) continue

    const id = typeof node.properties.id === 'string' ? node.properties.id : undefined
    const title = hastToString(node)
    const current = sections.at(-1)
    if (current?.level && level > current.level) {
      if (id) current.subsections.push({ id, title, level })
      continue
    }

    if (current) current.endIndex = index
    sections.push({
      type: 'section',
      id,
      title,
      level,
      startIndex: index,
      endIndex: children.length,
      subsections: [],
    })
  }

  const introEnd = sections[0]?.startIndex ?? children.length
  if (introEnd > 0) {
    sections.unshift({
      type: 'intro',
      title: 'intro',
      startIndex: 0,
      endIndex: introEnd,
      subsections: [],
    })
  }
  return sections
}

export const Slides: QuartzTransformerPlugin = () => ({
  name: 'Slides',
  htmlPlugins: () => [
    () => (tree: Root, file) => {
      if (file.data.frontmatter?.slides) file.data.slidesIndex = slideSections(tree)
    },
  ],
})

declare module 'vfile' {
  interface DataMap {
    slidesIndex: SlideSection[]
  }
}
