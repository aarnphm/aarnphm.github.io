import type {
  QuartzComponent,
  QuartzComponentConstructor,
  QuartzComponentProps,
} from '../../types/component'
import type { GarminMultisportSession } from '../../util/garmin-multisport'
import type { TimelineActivity } from '../../util/triathlon-timeline'
import { RACE_DISTANCES, type RaceDistance } from '../../plugins/stores/analytics'
import {
  emptyPayload,
  type ActivityKind,
  type StravaDay,
  type StravaPayload,
} from '../../plugins/stores/strava'
import { classNames } from '../../util/lang'
import { joinSegments, pathToRoot, resolveRelative } from '../../util/path'
import { TRI_RACE_DISTANCES } from '../../util/triathlon-calculator'
import { distCombined, raceDistanceValue } from '../../util/triathlon-card'
import { triathlonDaySlug } from '../../util/triathlon-date-route'
import { DEFAULT_TRIATHLON_PRESENTATION } from '../../util/triathlon-presentation'
// @ts-ignore
import script from '../scripts/triathlon.inline'
import style from '../styles/triathlon.scss'
import { TRI_ANALYTICS_BOOT_SCRIPT } from '../triathlon/analytics/boot'
import { SeasonSummary } from '../triathlon/SeasonSummary'
import { ShortcutHint } from '../triathlon/shell/ShortcutHint'
import { TRI_TAP_QUEUE_SCRIPT } from '../triathlon/shell/tap-queue'
import { PacePanel } from '../triathlon/tools/PaceChart'
import {
  AnalyticsPanel,
  CalcPanel,
  CalendarOverlay,
  CONVERSIONS,
  GearPanel,
  MapPanel,
} from './triathlon-panels'
import { FunOverlay } from './triathlon-panels/dialog-views'

const PX_PER_MIN = 2.4
const NORMALIZED_PX_PER_MIN = 1.2
const MAX_BAR = 300
const KNEE_BAR = 200
const MIN_SEG = 3
const REST_SEG = 7
const GAP_PX = 2
const RACE_TABLE_DISTANCES = TRI_RACE_DISTANCES.toSorted(
  ([left], [right]) =>
    RACE_DISTANCES.indexOf(left as RaceDistance) - RACE_DISTANCES.indexOf(right as RaceDistance),
)

const timelinePxPerMin = (sport: ActivityKind): number => {
  if (
    sport === 'bike' ||
    sport === 'run' ||
    sport === 'walk' ||
    sport === 'hike' ||
    sport === 'sauna'
  )
    return NORMALIZED_PX_PER_MIN
  return PX_PER_MIN
}

const isRestKind = (sport: string): boolean => sport === 'treatment' || sport === 'yoga'

// The home strip and its preview share one selection. The day log keeps the full payload.
function timelineDay(
  day: StravaDay,
  details: StravaPayload['details'],
  sessions: readonly GarminMultisportSession[],
  authoredRace: boolean,
) {
  const tagged = day.items.filter(item => item.raceSource)
  const recorded = tagged.length > 0 || day.hasMultisportRace
  const groups = recorded ? sessions.filter(session => session.race) : sessions
  let items = day.items
  if (recorded) {
    items = tagged
    // Before Garmin grouping, a race swim could end exactly at the first tagged transition.
    // Keep that leg on the authored triathlon without assigning it a Strava tag.
    if (
      authoredRace &&
      !day.hasMultisport &&
      tagged.some(item => item.sport === 'bike') &&
      tagged.some(item => item.sport === 'run')
    ) {
      const previous = day.items[day.items.indexOf(tagged[0]) - 1]
      const swim = previous?.sport === 'swim' && details[previous.id]
      const first = details[tagged[0].id]
      if (
        swim &&
        first &&
        Date.parse(swim.start) + swim.elapsedTimeS * 1000 === Date.parse(first.start)
      )
        items.unshift(previous)
    }
  } else if (groups.length) {
    const ids = new Set(groups.flatMap(session => session.legs.map(leg => leg.stravaId)))
    items = day.items.filter(item => ids.has(item.id))
  }
  return { date: day.date, items, groups, race: authoredRace || recorded }
}

// A hard clamp at MAX_BAR flattens every build-block day into one height. Above KNEE_BAR the
// day total follows KNEE + c·ln(1 + (h − KNEE)/c), with c solved so the longest day lands on
// MAX_BAR: slope 1 at the knee, so short days keep their linear px/min and long days keep order.
const timelineCompress = (longest: number): ((height: number) => number) => {
  if (longest <= MAX_BAR) return height => height
  const room = MAX_BAR - KNEE_BAR
  const over = longest - KNEE_BAR
  const reach = (c: number): number => c * Math.log1p(over / c)
  let lo = 0
  let hi = room
  while (reach(hi) < room) hi *= 2
  for (let i = 0; i < 48; i++) {
    const mid = (lo + hi) / 2
    if (reach(mid) < room) lo = mid
    else hi = mid
  }
  const c = (lo + hi) / 2
  return height =>
    height <= KNEE_BAR ? height : KNEE_BAR + c * Math.log1p((height - KNEE_BAR) / c)
}

export default (() => {
  const TriathlonPage: QuartzComponent = ({ fileData, displayClass }: QuartzComponentProps) => {
    const payload = fileData.stravaPayload ?? emptyPayload()
    const profile = `https://www.strava.com/athletes/${payload.athleteId || 'aarnphm'}`
    const recentLoc = Object.values(payload.details)
      .sort((a, b) => b.date.localeCompare(a.date))
      .find(d => d.location)?.location
    const location = String(recentLoc ?? fileData.frontmatter?.['location'] ?? 'Toronto')
    const target = String(fileData.frontmatter?.['triathlon'] ?? '')
    const race = String(fileData.frontmatter?.['race'] ?? '').trim()
    const raceDates = new Set((fileData.tracking?.races ?? []).map(r => r.date))
    const trackByDate = new Map((fileData.tracking?.days ?? []).map(d => [d.date, d]))

    const yearStarts: { year: string; index: number }[] = []
    let lastYear = ''
    payload.days.forEach((d, i) => {
      const y = d.date.slice(0, 4)
      if (y !== lastYear) {
        yearStarts.push({ year: y, index: i })
        lastYear = y
      }
    })

    const dayBars = payload.days.map(day => {
      const d = timelineDay(
        day,
        payload.details,
        fileData.stravaPayload?.dailyAnalytics[day.date]?.multisport ?? [],
        raceDates.has(day.date),
      )
      if (d.groups.length && !d.items.length) {
        const elapsed = d.groups.reduce((sum, session) => sum + (session.elapsedTimeS ?? 0), 0)
        return {
          ...d,
          segRaw: [],
          scalable: Math.max(MIN_SEG, (elapsed / 60) * NORMALIZED_PX_PER_MIN),
          gaps: 0,
        }
      }
      const segRaw = d.items.map(it =>
        isRestKind(it.sport)
          ? REST_SEG
          : Math.max(MIN_SEG, (it.durationS / 60) * timelinePxPerMin(it.sport)),
      )
      const scalable = d.items.reduce((a, it, i) => (isRestKind(it.sport) ? a : a + segRaw[i]), 0)
      const gaps = d.race || d.groups.length ? 0 : Math.max(0, d.items.length - 1) * GAP_PX
      return { ...d, segRaw, scalable, gaps }
    })
    const compress = timelineCompress(
      dayBars.reduce((longest, bar) => Math.max(longest, bar.scalable + bar.gaps), 0),
    )

    return (
      <article
        class={classNames(displayClass, 'triathlon', 'main-col', 'popover-hint')}
        data-map-path={joinSegments(pathToRoot(fileData.slug!), 'static/strava-map.json')}
        data-detail-path={joinSegments(pathToRoot(fileData.slug!), 'static/strava-detail.json')}
        data-analytics-path={joinSegments(pathToRoot(fileData.slug!), 'static/analytics.json')}
        data-oura-detail-path={joinSegments(pathToRoot(fileData.slug!), 'static/oura-detail.json')}
        data-location={location}
      >
        <div class="tri-head">
          <button
            class="tri-cmdk-trigger tri-key-anchor"
            type="button"
            aria-label="command palette"
            aria-controls="tri-command-palette"
            aria-expanded="false"
            aria-haspopup="dialog"
            data-i18n-aria-label="command palette"
            aria-keyshortcuts="Meta+k Control+k"
          >
            <span data-i18n="command">command</span>
            <ShortcutHint>⌘/ctrl k</ShortcutHint>
          </button>
          <a
            class="tri-total tri-key-anchor"
            href={profile}
            target="_blank"
            rel="noopener noreferrer"
          >
            <span
              class="tri-dist tri-unit-distance"
              data-km={payload.totalKm}
              data-kind="combined"
              data-gloss="herodist"
              tabindex={0}
            >
              {distCombined(DEFAULT_TRIATHLON_PRESENTATION, payload.totalKm)}
            </span>
            <ShortcutHint>g s</ShortcutHint>
          </a>
          <a class="tri-total tri-key-anchor" data-no-popover href="/">
            <span data-i18n="home">home</span>
            <ShortcutHint>g h</ShortcutHint>
          </a>
        </div>

        <div class="tri-strip">
          <div class="tri-scroll-shell" data-scrollable="true" data-scroll-end="false">
            <div class="tri-scroll-viewport">
              <div class="tri-scroll" id="tri-activity-timeline">
                <div class="tri-track">
                  <nav
                    class="tri-bars"
                    aria-label={`${payload.totalCount} sessions, bar height by duration with cycling, running, walking, hiking, and sauna on the same scale, long days compressed`}
                  >
                    {dayBars.map(d => {
                      const multisport = d.groups.length > 0
                      const rest = !multisport && d.items.length === 0
                      const track = trackByDate.get(d.date)
                      const daySlug = triathlonDaySlug(d.date)
                      const { segRaw, scalable, gaps } = d
                      const scale = scalable > 0 ? (compress(scalable + gaps) - gaps) / scalable : 1
                      return (
                        <a
                          class={`tri-bar${rest ? '' : ' tri-bar--day'}${d.race ? ' tri-bar--race' : ''}`}
                          href={daySlug ? resolveRelative(fileData.slug!, daySlug) : undefined}
                          aria-label={[d.date, multisport && 'Garmin multisport', d.race && 'race']
                            .filter(Boolean)
                            .join(' · ')}
                          data-multisport={multisport || undefined}
                          data-no-popover
                          data-ids={d.items.length ? d.items.map(i => i.id).join(',') : undefined}
                          data-date-iso={d.date}
                          data-timeline-activities={JSON.stringify(
                            d.items.flatMap(item => {
                              const activity = payload.details[item.id]
                              if (!activity) return []
                              const summary: TimelineActivity = {
                                sport: activity.sport,
                                ...(activity.electric && { electric: true }),
                                raceSource: activity.raceSource,
                                name: activity.name,
                                distanceKm: activity.distanceKm,
                                movingTimeS: activity.movingTimeS,
                              }
                              return [summary]
                            }),
                          )}
                          data-event={track?.event ?? (track?.race ? 'race' : undefined)}
                        >
                          {!d.items.length ? (
                            <span
                              class="tri-seg"
                              style={`height:${rest ? REST_SEG : compress(scalable)}px`}
                            />
                          ) : (
                            d.items.map((it, i) => (
                              <span
                                class={`tri-seg${isRestKind(it.sport) ? ' tri-seg--treatment' : ''}`}
                                data-race-source={it.raceSource}
                                style={`height:${(isRestKind(it.sport) ? segRaw[i] : segRaw[i] * scale).toFixed(1)}px`}
                              />
                            ))
                          )}
                        </a>
                      )
                    })}
                  </nav>
                  <div class="tri-axis">
                    {yearStarts.map(({ year, index }) => (
                      <span
                        class="tri-axis-year"
                        data-year={year}
                        style={`--tri-year-index:${index}`}
                      >
                        {year}
                      </span>
                    ))}
                    {yearStarts[0] && (
                      <span class="tri-axis-pinned" aria-hidden="true">
                        {yearStarts[0].year}
                      </span>
                    )}
                  </div>
                </div>
              </div>
              <span class="tri-scroll-fade" aria-hidden="true" />
            </div>
          </div>
          <aside class="tri-pop" aria-hidden="true" />
        </div>

        <SeasonSummary
          totals={payload.totals}
          strengthTotal={payload.strengthTotal}
          activities={Object.values(payload.details)}
        />

        <div class="tri-note">
          <div class="tri-conv">
            {CONVERSIONS.flatMap(([k, v]) => [
              <span class="tri-conv-k">{k}</span>,
              <span class="tri-conv-v">{v}</span>,
            ])}
          </div>
          <table class="tri-cheat">
            <thead>
              <tr>
                <th>
                  <button class="tri-cheat-unit" type="button">
                    mi
                  </button>
                </th>
                <th data-i18n="swim">swim</th>
                <th data-i18n="bike">bike</th>
                <th data-i18n="run">run</th>
              </tr>
            </thead>
            <tbody>
              {RACE_TABLE_DISTANCES.map(([label, s, b, r]) => (
                <tr>
                  <th>
                    {label === target ? (
                      <span
                        class="tri-cheat-target"
                        data-gloss={race ? '' : undefined}
                        data-gloss-def={race || undefined}
                        aria-label={race ? `${label}: ${race}` : undefined}
                        tabindex={race ? 0 : undefined}
                      >
                        {label}
                        <span class="tri-cheat-sticker" aria-hidden="true">
                          🎯
                        </span>
                      </span>
                    ) : (
                      label
                    )}
                  </th>
                  <td data-km={s}>{raceDistanceValue(DEFAULT_TRIATHLON_PRESENTATION, s)}</td>
                  <td data-km={b}>{raceDistanceValue(DEFAULT_TRIATHLON_PRESENTATION, b)}</td>
                  <td data-km={r}>{raceDistanceValue(DEFAULT_TRIATHLON_PRESENTATION, r)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div class="tri-note-foot">
            <GearPanel
              maintenance={fileData.triathlonMaintenance}
              equipment={fileData.triathlonRenderData?.equipment}
            />
            <PacePanel />
            <button class="tri-analytics-btn tri-key-anchor" type="button">
              <span data-i18n="analytics">analytics</span>
              <ShortcutHint>g a</ShortcutHint>
            </button>
            <button class="tri-map-btn tri-key-anchor" type="button">
              <span data-i18n="map">map</span>
              <ShortcutHint>g m</ShortcutHint>
            </button>
            <button
              class="tri-calendar-btn tri-key-anchor"
              type="button"
              aria-controls="tri-calendar-panel"
              aria-expanded="false"
              aria-haspopup="dialog"
            >
              <span data-i18n="calendar">calendar</span>
              <ShortcutHint>g e</ShortcutHint>
            </button>
            <button class="tri-calc-btn tri-key-anchor" type="button">
              <span data-i18n="calculator">calculator</span>
              <ShortcutHint>g c</ShortcutHint>
            </button>
            <button
              class="tri-fun-btn tri-key-anchor"
              type="button"
              aria-controls="tri-fun-panel"
              aria-expanded="false"
              aria-haspopup="dialog"
            >
              <span data-i18n="fun">fun</span>
              <ShortcutHint>g u</ShortcutHint>
            </button>
            <a
              class="tri-credit"
              href="https://rauno.me/run"
              target="_blank"
              rel="noopener noreferrer"
            >
              <i data-i18n="inspired by rauno">inspired by rauno</i>
            </a>
          </div>
        </div>
        <CalcPanel defaultDistance={target} />

        <AnalyticsPanel />
        <MapPanel />
        <CalendarOverlay renderData={fileData.triathlonRenderData} />
        <FunOverlay />
      </article>
    )
  }

  TriathlonPage.css = style
  TriathlonPage.beforeDOMLoaded = `${TRI_ANALYTICS_BOOT_SCRIPT};${TRI_TAP_QUEUE_SCRIPT}`
  TriathlonPage.afterDOMLoaded = script

  return TriathlonPage
}) satisfies QuartzComponentConstructor
