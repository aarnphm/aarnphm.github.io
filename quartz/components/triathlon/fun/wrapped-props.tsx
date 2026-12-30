import type { WrappedStory } from './wrapped-stories'
import { props } from './wrapped-paper-plates'

type Prop = keyof typeof props

// Card first: over its top right corner, its left and right edges, below it. Then the side
// panel: beside the caption, below the buttons.
const around: Record<WrappedStory['id'], readonly Prop[]> = {
  year: ['bloom', 'ptube', 'leaf', 'brush', 'medal', 'pencil'],
  swim: ['ring', 'goggles', 'banana', 'peg', 'duck', 'brush'],
  bike: ['cog', 'bidon', 'bolt', 'banana', 'coffee', 'leaf'],
  run: ['cone', 'medal', 'bidon', 'shoe', 'clock', 'pencil'],
  prs: ['clock', 'cone', 'bolt', 'shoe', 'medal', 'brush'],
  power: ['bolt', 'cog', 'bidon', 'coffee', 'cog', 'banana'],
  ftp: ['bolt', 'pin', 'medal', 'brush', 'cog', 'banana'],
  pace: ['cone', 'clock', 'bidon', 'banana', 'shoe', 'pencil'],
  places: ['plane', 'pin', 'leaf', 'pencil', 'pin', 'brush'],
  park: ['blossom', 'bidon', 'leaf', 'blossom', 'cog', 'banana'],
  mix: ['peg', 'goggles', 'bidon', 'shoe', 'duck', 'peg'],
  streak: ['duck', 'medal', 'pot', 'pencil', 'clock', 'leaf'],
  peak: ['moon', 'coffee', 'bolt', 'banana', 'clock', 'shoe'],
  week: ['pot', 'coffee', 'peg', 'brush', 'clock', 'pencil'],
  words: ['books', 'coffee', 'ptube', 'pencil', 'plane', 'brush'],
  topics: ['pencil', 'books', 'pin', 'brush', 'coffee', 'leaf'],
  notes: ['pot', 'leaf', 'coffee', 'pencil', 'bloom', 'brush'],
  burst: ['coffee', 'books', 'clock', 'plane', 'bolt', 'pencil'],
}

const size = (name: Prop) => {
  const [width, height] = props[name]
  return { '--w': width, aspectRatio: `${width} / ${height}` }
}

const source = (name: string) => `/static/triathlon/wrapped/paper/${name}.webp`

/** Resolves once the page can show the paper and this story's things without a gap. */
export const sheetsReady = (story: WrappedStory['id']) =>
  Promise.allSettled(
    ['card', 'shadow', 'marker', 'wordmark', ...around[story]].map(name => {
      const image = new Image()
      image.src = source(name)
      return image.decode()
    }),
  )

/** The things lying around the card. They carry no information, so readers skip them. */
export const Props = ({ story }: { story: WrappedStory['id'] }) =>
  [around[story].slice(0, 4), around[story].slice(4)].map((names, side) => (
    <div key={side} data-side={side ? 'panel' : 'card'}>
      {names.map((name, slot) => (
        <img
          key={story + slot}
          src={source(name)}
          alt=""
          draggable={false}
          data-slot={slot}
          style={size(name)}
        />
      ))}
    </div>
  ))
