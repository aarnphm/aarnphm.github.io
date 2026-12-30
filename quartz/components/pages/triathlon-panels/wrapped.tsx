import type { WrappedYear } from '../../../util/triathlon-wrapped'

const Playback = () => (
  <div class="tri-wrap-player" role="group" aria-label="poster controls">
    <button
      type="button"
      data-wrap-prev
      aria-label="previous poster"
      aria-keyshortcuts="k ArrowLeft"
    >
      ←
    </button>
    <button type="button" data-wrap-motion aria-label="pause animation" title="pause animation">
      <svg width="12" height="12" fill="currentColor" viewBox="0 0 12 12" aria-hidden="true">
        <path d="M2 1h3v10H2zM7 1h3v10H7z" />
        <path d="M2 1 11 6 2 11Z" />
      </svg>
    </button>
    <button type="button" data-wrap-next aria-label="next poster" aria-keyshortcuts="j ArrowRight">
      →
    </button>
    <button
      type="button"
      data-wrap-play
      aria-label="advance automatically"
      title="advance automatically"
      aria-pressed="false"
    >
      auto
    </button>
  </div>
)

export const WrappedPanel = ({ years = [] }: { years?: WrappedYear[] }) => (
  <section
    class="tri-fun-pane"
    id="wrapped"
    role="tabpanel"
    aria-labelledby="tri-fun-wrapped-tab"
    tabindex={0}
    data-keyboard-scroll
    hidden
  >
    {years.length ? (
      <div class="tri-wrap">
        <script
          type="application/json"
          class="tri-wrap-data"
          dangerouslySetInnerHTML={{ __html: JSON.stringify(years).replace(/</g, '\\u003c') }}
        />
        <header class="tri-wrap-heading">
          <h1>wrapped</h1>
          <div class="tri-wrap-edition">{years[0].year}</div>
          <Playback />
        </header>
        <canvas width="1080" height="1350" role="img" aria-label="triathlon wrapped" />
        <div class="tri-wrap-intro" aria-live="polite" aria-atomic="true" />
        <div class="tri-wrap-index" role="group" aria-label="choose a poster" />
        <div class="tri-wrap-share">
          <div class="tri-wrap-controls">
            <div class="tri-wrap-actions" role="group" aria-label="poster actions">
              <button
                type="button"
                data-wrap-invert
                aria-label="invert poster colours"
                aria-pressed="false"
                title="invert poster colours"
              >
                <svg width="15" height="15" viewBox="0 0 20 20" aria-hidden="true">
                  <circle
                    cx="10"
                    cy="10"
                    r="8.5"
                    fill="none"
                    stroke="currentColor"
                    stroke-width="1.5"
                  />
                  <path d="M10 1.5a8.5 8.5 0 0 0 0 17Z" fill="currentColor" />
                </svg>
              </button>
              <button type="button" data-wrapped-share hidden>
                share
              </button>
              <button type="button" data-wrapped-save aria-label="save png" title="save png">
                <span>save&nbsp;</span>png
              </button>
              <button
                type="button"
                data-wrapped-clip
                hidden
                aria-label="save video"
                title="save video"
              >
                video
              </button>
              <button type="button" data-wrapped-copy aria-label="copy link" title="copy link">
                <span>copy&nbsp;</span>
                link
              </button>
              <button
                type="button"
                data-wrapped-image
                hidden
                aria-label="copy image"
                title="copy image"
              >
                <span>copy&nbsp;</span>
                image
              </button>
            </div>
            <div class="tri-wrap-gears" role="group" aria-label="rear shifting" hidden>
              <button
                type="button"
                data-shift-down
                aria-label="shift down, easier gear"
                title="easier gear"
                aria-keyshortcuts="ArrowDown"
              >
                ↓<span>&nbsp;easier</span>
              </button>
              <span data-gear aria-live="polite" aria-atomic="true" />
              <button
                type="button"
                data-shift-up
                aria-label="shift up, harder gear"
                title="harder gear"
                aria-keyshortcuts="ArrowUp"
              >
                <span>harder&nbsp;</span>↑
              </button>
            </div>
          </div>
          <div data-wrapped-status role="status" />
        </div>
      </div>
    ) : (
      <p class="tri-hp-empty">
        no swims, rides or runs in the log yet.{' '}
        <a class="internal" href="/triathlon/on">
          open the activity log
        </a>
      </p>
    )}
  </section>
)
