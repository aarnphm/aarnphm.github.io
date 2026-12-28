import { QuartzComponent, QuartzComponentConstructor } from '../types/component'
import style from './styles/streamSearch.scss'

export interface StreamSearchOptions {
  placeholder?: string
}

const defaultOptions: StreamSearchOptions = { placeholder: 'search stream...' }

export default ((userOpts?: Partial<StreamSearchOptions>) => {
  const StreamSearch: QuartzComponent = () => {
    const opts = { ...defaultOptions, ...userOpts }

    return (
      <div class="stream-search-container">
        <search class="stream-search-form" aria-label="Stream">
          <input
            type="text"
            class="stream-search-input"
            placeholder={opts.placeholder}
            autocomplete="off"
            aria-label="Search stream entries"
          />
        </search>
      </div>
    )
  }

  StreamSearch.css = style

  return StreamSearch
}) satisfies QuartzComponentConstructor
