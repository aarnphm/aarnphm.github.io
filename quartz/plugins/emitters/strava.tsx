import { Node } from 'unist'
import type { TriathlonRenderData } from '../../components/triathlon/render-data'
import { defaultContentPageLayout, sharedPageComponents } from '../../../quartz.layout'
import { FullPageLayout } from '../../cfg'
import { Cursor, TriathlonPage } from '../../components'
import HeaderConstructor from '../../components/Header'
import { CONVERSIONS, GEAR, type TriView } from '../../components/pages/triathlon-panels'
import TriathlonDayPage from '../../components/pages/TriathlonDayPage'
import { TriathlonSubPage } from '../../components/pages/TriathlonSubPage'
import { pageResources, renderPage } from '../../components/renderPage'
import { QuartzComponentProps } from '../../types/component'
import { QuartzEmitterPlugin } from '../../types/plugin'
import {
  defaultEmitterConcurrency,
  defaultIoConcurrency,
  mapConcurrent,
} from '../../util/async-pool'
import { isDevelopmentBuild } from '../../util/build-mode'
import { hashContent } from '../../util/content-hash'
import { BuildCtx, contentDataFor } from '../../util/ctx'
import { buildHighParkLoops } from '../../util/high-park-loops'
import { onModuleRelease, releasedOnReload } from '../../util/module-caches'
import { FilePath, FullSlug, pathToRoot } from '../../util/path'
import { StaticResources } from '../../util/resources'
import { serializeStravaDetails, serializeStravaMapPayload } from '../../util/strava-detail'
import { loadStravaDataSync, type LoadedStravaPayload } from '../../util/strava-payload'
import { readTrainingPeaksCalendar } from '../../util/trainingpeaks-calendar-cache'
import { parseTriathlonCalendars, serializeTriathlonCalendar } from '../../util/triathlon-calendar'
import {
  triathlonActivityFeedRoutes,
  triathlonDateFromSlug,
  triathlonDaySlug,
  triathlonFeedScopeFromSlug,
} from '../../util/triathlon-date-route'
import { buildTriathlonEquipment } from '../../util/triathlon-equipment'
import { buildTriathlonHubPreview, triathlonHubPreviewSlug } from '../../util/triathlon-hub-preview'
import {
  parseTriathlonMaintenance,
  type TriathlonMaintenance,
} from '../../util/triathlon-maintenance'
import { buildTriathlonMarkdown, type TriathlonMarkdownView } from '../../util/triathlon-markdown'
import {
  buildTriathlonCalendarPreview,
  buildTriathlonPreview,
  triathlonCalendarPreviewSlug,
  triathlonPreviewSlug,
} from '../../util/triathlon-preview'
import { buildStravaActivityIndex } from '../../util/triathlon-shortcut'
import { wrappedEditions } from '../../util/triathlon-wrapped'
import { loadVaultWriting } from '../../util/vault-writing-cache'
import { buildDataFeed, parseVo2Lab } from '../stores/analytics'
import { buildMatchedRides, emptyMatchedRides } from '../stores/matched-rides'
import { buildMatchedRuns, emptyMatchedRuns } from '../stores/matched-runs'
import { defaultProcessedContent, ProcessedContent, QuartzPluginData } from '../vfile'
import { removeWritten, write } from './helpers'
import { createOgImageGenerator } from './ogImage'
import {
  cacheDataFeed,
  isTriathlon,
  stravaDetailPayload,
  TRI_SUBVIEWS,
  TRIATHLON_FEED_REDIRECT,
  triathlonDescription,
} from './strava-helpers'
import { linkTrainingCalendar, serializeTrainingCalendar } from './strava-training-calendar'

export const Strava: QuartzEmitterPlugin<Partial<FullPageLayout>> = userOpts => {
  const opts: FullPageLayout = {
    ...sharedPageComponents,
    ...defaultContentPageLayout,
    ...userOpts,
    header: [Cursor()],
    beforeBody: [],
    afterBody: [],
    sidebar: [],
    pageBody: TriathlonPage(),
  }

  const { head: Head, header, beforeBody, pageBody, afterBody, sidebar, footer: Footer } = opts
  const Header = HeaderConstructor()
  const DayPage = TriathlonDayPage()
  let emittedTemporalSlugs = new Set<FullSlug>()
  const dayRenderCache = releasedOnReload(new Map<FullSlug, string>())
  onModuleRelease(() => {
    emittedTemporalSlugs.clear()
  })

  async function* emitAll(
    ctx: BuildCtx,
    content: ProcessedContent[],
    resources: StaticResources,
  ): AsyncGenerator<FilePath> {
    const nextTemporalSlugs = new Set<FullSlug>()
    const generateOgImage = isDevelopmentBuild(ctx.argv) ? null : await createOgImageGenerator(ctx)
    const queueOgImage = generateOgImage ? (data: QuartzPluginData) => generateOgImage(data) : null

    const allFiles = contentDataFor(content)
    for (const [tree, file] of content) {
      if (!isTriathlon(file.data)) continue
      const since = file.data.frontmatter?.['strava']
      const maintenance = parseTriathlonMaintenance(file.data.frontmatter?.['maintenance'])
      const calendars = parseTriathlonCalendars(
        file.data.frontmatter?.['calendar'],
        file.data.frontmatter?.['events'],
      )
      const calendar = calendars.at(-1) ?? null
      const importedTrainingCalendar = await readTrainingPeaksCalendar()
      const tracking = file.data.tracking
      const stravaData = loadStravaDataSync(
        typeof since === 'string' ? since : undefined,
        tracking,
        {
          weights: tracking?.days,
          events: tracking?.races,
          dexa: file.data.frontmatter?.['dexa'],
          vo2labs: file.data.frontmatter?.['vo2max'],
        },
        ctx.argv.directory,
      )
      const { payload, analytics, trackedCache, sources, generatedAt } = stravaData
      const { strava: cache, oura, apple, garmin, weather } = sources
      const vo2labs = parseVo2Lab(file.data.frontmatter?.['vo2max'])
      const latestVo2 = vo2labs.at(-1)
      const detailActivityIds = new Set(Object.keys(payload.details))
      const matchedActivities = trackedCache
        ? Object.values(trackedCache.activities).filter(activity =>
            detailActivityIds.has(String(activity.id)),
          )
        : []
      const { calendar: trainingCalendar, plannedActivityIds } = linkTrainingCalendar(
        importedTrainingCalendar,
        matchedActivities,
        stravaData,
      )
      const matchedRuns = cache
        ? buildMatchedRuns(matchedActivities, trackedCache?.streams ?? {})
        : emptyMatchedRuns()
      const matchedRides = cache
        ? buildMatchedRides(matchedActivities, trackedCache?.streams ?? {})
        : emptyMatchedRides()
      const dailyAnalytics = payload.dailyAnalytics
      const renderPayload = payload
      const detailPayload = stravaDetailPayload(payload, {
        vt1Hr: latestVo2?.vt1Hr ?? null,
        matchedRuns,
        matchedRides,
      })
      const detailArtifacts = serializeStravaDetails(detailPayload)
      const equipment = buildTriathlonEquipment(cache)
      const highParkLoops = buildHighParkLoops(Object.values(payload.details), cache?.streams)
      // The log sets membership (details can include older power records). Sum tracked
      // metres before rounding, as the season totals do, rather than adding display values.
      const wrapped = wrappedEditions(
        payload.days.flatMap(({ date, items }) =>
          items.flatMap(({ id, sport, durationS }) => {
            const activity = trackedCache?.activities[id]
            if (!activity) return []
            return [
              {
                id,
                date,
                sport,
                movingTimeS: durationS,
                distanceKm: activity.distance / 1000,
                elevationM: activity.totalElevationGain,
                location: payload.details[id]?.location,
                virtual: payload.details[id]?.virtual,
                bestEfforts: payload.details[id]?.bestEfforts,
              },
            ]
          }),
        ),
        highParkLoops,
        analytics.bestEfforts,
        calendars,
        payload.zones.ftp,
        loadVaultWriting(),
      )
      const triathlonRenderData: TriathlonRenderData = {
        highParkLoops,
        wrapped,
        analytics,
        weather: weather?.current ?? null,
        equipment,
        calendar,
        calendars,
      }
      const dataFeed = buildDataFeed(trackedCache, analytics, {
        oura,
        apple,
        weather,
        garmin,
        weights: tracking?.days,
        trainingExclusions: tracking?.trainingExclusions,
        zones: payload.zones,
        activityDetails: payload.details,
        generatedAt,
      })
      await cacheDataFeed(dataFeed)
      yield* await Promise.all([
        ...detailArtifacts.shards.map(shard =>
          write({
            ctx,
            slug: `static/strava-detail/${shard.name}`,
            ext: '.json',
            content: shard.content,
          }),
        ),
        write({
          ctx,
          slug: 'static/strava-detail' as FullSlug,
          ext: '.json',
          content: detailArtifacts.manifest,
        }),
        write({
          ctx,
          slug: 'static/strava-activity-index' as FullSlug,
          ext: '.json',
          content: JSON.stringify(buildStravaActivityIndex(payload.details)),
        }),
        write({
          ctx,
          slug: 'static/strava-map' as FullSlug,
          ext: '.json',
          content: serializeStravaMapPayload(payload.details, {
            shardById: detailArtifacts.shardById,
            zones: detailPayload.zones,
            powerCurveYear: detailPayload.powerCurveYear,
            criticalPower: detailPayload.criticalPower,
            criticalPowerYear: detailPayload.criticalPowerYear,
            ftp: detailPayload.ftp,
            goalFtp: detailPayload.goalFtp,
            vt1Hr: detailPayload.vt1Hr,
          }),
        }),
        write({
          ctx,
          slug: 'static/analytics' as FullSlug,
          ext: '.json',
          content: JSON.stringify(analytics),
        }),
        write({
          ctx,
          slug: 'static/oura-detail' as FullSlug,
          ext: '.json',
          content: JSON.stringify(oura?.details ?? {}),
        }),
        write({
          ctx,
          slug: 'static/training-calendar',
          ext: '.json',
          content: await serializeTrainingCalendar(trainingCalendar),
        }),
        write({ ctx, slug: 'static/triathlon/data' as FullSlug, ext: '.jsonl', content: dataFeed }),
        write({
          ctx,
          slug: 'triathlon/calendar',
          ext: '.ics',
          content: serializeTriathlonCalendar(calendar),
        }),
        write({
          ctx,
          slug: triathlonCalendarPreviewSlug(),
          ext: '.json',
          content: JSON.stringify(buildTriathlonCalendarPreview(calendars)),
        }),
        write({
          ctx,
          slug: triathlonHubPreviewSlug(),
          ext: '.json',
          content: JSON.stringify(
            buildTriathlonHubPreview(
              Object.values(payload.details),
              new Date().toISOString().slice(0, 10),
            ),
          ),
        }),
        ...calendars.map(season =>
          write({
            ctx,
            slug: `triathlon/calendar/${season.year}`,
            ext: '.ics',
            content: serializeTriathlonCalendar(season),
          }),
        ),
      ])
      const slug = file.data.slug!
      const externalResources = pageResources(pathToRoot(slug), resources, ctx)
      const componentData: QuartzComponentProps = {
        ctx,
        fileData: {
          ...file.data,
          stravaPayload: renderPayload,
          triathlonMaintenance: maintenance,
          triathlonRenderData,
        },
        externalResources,
        cfg: ctx.cfg.configuration,
        children: [],
        tree: tree as Node,
        allFiles,
      }
      const html = renderPage(ctx, slug, componentData, opts, externalResources, false)
      yield await write({ ctx, content: html, slug, ext: '.html' })

      const subMarkdown = (
        view: TriathlonMarkdownView,
        subSlug: FullSlug,
        title: string,
        description: string,
        scopePrefix: string,
      ): string =>
        buildTriathlonMarkdown({
          view,
          slug: subSlug,
          title,
          description,
          baseUrl: ctx.cfg.configuration.baseUrl,
          scopePrefix,
          dataFeed,
          highParkLoops: triathlonRenderData.highParkLoops,
          analytics,
          payload,
          calendar,
          tools: { conversions: CONVERSIONS, gear: GEAR, maintenance, equipment },
        })

      const renderSubPage = async (
        subSlug: FullSlug,
        view: TriView,
        title: string,
        scopePrefix = '',
      ): Promise<FilePath[]> => {
        const description = triathlonDescription(view, payload.totalCount, scopePrefix)
        const markdown = subMarkdown(view, subSlug, title, description, scopePrefix)
        const [subTree, subFile] = defaultProcessedContent({
          slug: subSlug,
          text: description,
          rawDescription: description,
          frontmatter: {
            title,
            description,
            socialDescription: description,
            generatedSocialImage: true,
            pageLayout: 'triathlon',
            tags: [],
          },
        })
        const subResources = pageResources(pathToRoot(subSlug), resources, ctx)
        const subData: QuartzComponentProps = {
          ctx,
          fileData: {
            ...subFile.data,
            stravaPayload: renderPayload,
            triathlonMaintenance: maintenance,
            triathlonRenderData,
          },
          externalResources: subResources,
          cfg: ctx.cfg.configuration,
          children: [],
          tree: subTree as Node,
          allFiles,
        }
        const subHtml = renderPage(
          ctx,
          subSlug,
          subData,
          { ...opts, pageBody: TriathlonSubPage(view, file.data.frontmatter?.['triathlon']) },
          subResources,
          true,
        )
        const outputs = await Promise.all([
          write({ ctx, content: subHtml, slug: subSlug, ext: '.html' }),
          write({ ctx, content: markdown, slug: subSlug, ext: '.md' }),
          ...(queueOgImage ? [queueOgImage(subFile.data)] : []),
        ])
        return outputs
      }
      yield* (
        await mapConcurrent(TRI_SUBVIEWS, defaultIoConcurrency, view =>
          renderSubPage(`triathlon/${view}` as FullSlug, view, `triathlon · ${view}`),
        )
      ).flat()
      const legacyFeedSlug = 'triathlon/feed' as FullSlug
      yield* await Promise.all([
        write({ ctx, content: TRIATHLON_FEED_REDIRECT, slug: legacyFeedSlug, ext: '.html' }),
        write({
          ctx,
          content: subMarkdown(
            'feed',
            legacyFeedSlug,
            'triathlon · feed',
            triathlonDescription('feed', payload.totalCount),
            '',
          ),
          slug: legacyFeedSlug,
          ext: '.md',
        }),
      ])

      const feedRoutes = triathlonActivityFeedRoutes(
        Object.fromEntries(payload.days.map(day => [day.date, { date: day.date }])),
      )
      for (const { slug: feedSlug } of feedRoutes) nextTemporalSlugs.add(feedSlug)
      yield* (
        await mapConcurrent(feedRoutes, defaultIoConcurrency, ({ slug: feedSlug, title }) =>
          renderSubPage(feedSlug, 'on', title, triathlonFeedScopeFromSlug(feedSlug)?.prefix ?? ''),
        )
      ).flat()

      const dayRoutes = payload.days.flatMap(day => {
        const slug = triathlonDaySlug(day.date)
        return slug ? [{ date: day.date, slug }] : []
      })
      for (const { slug: daySlug } of dayRoutes) nextTemporalSlugs.add(daySlug)
      const location = file.data.frontmatter?.['location']
      const activityLoads = new Map(analytics.activities.map(activity => [activity.id, activity]))
      const dailyLoads = new Map(analytics.daily.map(day => [day.date, day]))
      const detailEntriesByDate = new Map<
        string,
        Array<[string, (typeof payload.details)[string]]>
      >()
      const detailsByDate = new Map<string, Array<(typeof payload.details)[string]>>()
      for (const entry of Object.entries(payload.details)) {
        const [, detail] = entry
        let entries = detailEntriesByDate.get(detail.date)
        if (!entries) {
          entries = []
          detailEntriesByDate.set(detail.date, entries)
        }
        entries.push(entry)
        let details = detailsByDate.get(detail.date)
        if (!details) {
          details = []
          detailsByDate.set(detail.date, details)
        }
        details.push(detail)
      }
      const trackingByDate = new Map(tracking?.days?.map(day => [day.date, day]) ?? [])
      const dayRenderCacheEligible = ctx.argv.watch
      const globalDayKey = dayRenderCacheEligible
        ? hashContent({
            payload: { ...payload, details: undefined, health: undefined },
            plannedActivityIds,
            maintenance,
            location,
            today: new Date().toISOString().slice(0, 10),
          })
        : ''
      yield* (
        await mapConcurrent(
          dayRoutes,
          defaultEmitterConcurrency,
          async ({ date, slug: daySlug }) => {
            if (dayRenderCacheEligible) {
              const dayKey = hashContent({
                activities: detailEntriesByDate.get(date) ?? [],
                health: payload.health[date] ?? null,
                dailyAnalytics: dailyAnalytics[date] ?? null,
                tracking: trackingByDate.get(date) ?? null,
                global: globalDayKey,
              })
              if (dayRenderCache.get(daySlug) === dayKey) return []
              dayRenderCache.set(daySlug, dayKey)
            }
            const title = `triathlon · ${date}`
            const description = triathlonDescription('day', payload.totalCount, date)
            const markdown = buildTriathlonMarkdown({
              view: 'day',
              slug: daySlug,
              title,
              description,
              baseUrl: ctx.cfg.configuration.baseUrl,
              scopePrefix: date,
              dataFeed,
              analytics,
              payload,
              tools: { conversions: CONVERSIONS, gear: GEAR, maintenance, equipment },
            })
            const track = trackingByDate.get(date)
            const preview = buildTriathlonPreview({
              date,
              details: detailsByDate.get(date) ?? [],
              activities: activityLoads,
              daily: dailyLoads.get(date) ?? null,
              event: track?.event ?? (track?.race ? 'race' : null),
            })
            const [dayTree, dayFile] = defaultProcessedContent({
              slug: daySlug,
              filePath: file.data.filePath,
              tracking: file.data.tracking,
              text: description,
              rawDescription: description,
              frontmatter: {
                title,
                description,
                socialDescription: description,
                generatedSocialImage: true,
                pageLayout: 'triathlon',
                tags: [],
                ...(typeof location === 'string' ? { location } : {}),
              },
            })
            const dayResources = pageResources(pathToRoot(daySlug), resources, ctx)
            const dayData: QuartzComponentProps = {
              ctx,
              fileData: {
                ...dayFile.data,
                stravaPayload: renderPayload,
                trainingPlannedActivities: plannedActivityIds,
              },
              externalResources: dayResources,
              cfg: ctx.cfg.configuration,
              children: [],
              tree: dayTree as Node,
              allFiles,
            }
            const dayHtml = renderPage(
              ctx,
              daySlug,
              dayData,
              { ...opts, pageBody: DayPage },
              dayResources,
              true,
            )
            return Promise.all([
              write({ ctx, content: dayHtml, slug: daySlug, ext: '.html' }),
              write({ ctx, content: markdown, slug: daySlug, ext: '.md' }),
              write({
                ctx,
                content: JSON.stringify(preview),
                slug: triathlonPreviewSlug(date),
                ext: '.json',
              }),
              ...(queueOgImage ? [queueOgImage(dayFile.data)] : []),
            ])
          },
        )
      ).flat()
    }
    await Promise.all(
      [...emittedTemporalSlugs]
        .filter(temporalSlug => !nextTemporalSlugs.has(temporalSlug))
        .flatMap(temporalSlug => {
          const date = triathlonDateFromSlug(temporalSlug)
          return [
            removeWritten(ctx, temporalSlug, '.html'),
            removeWritten(ctx, temporalSlug, '.md'),
            removeWritten(ctx, `${temporalSlug}-og-image`, '.webp'),
            ...(date ? [removeWritten(ctx, triathlonPreviewSlug(date), '.json')] : []),
          ]
        }),
    )
    emittedTemporalSlugs = nextTemporalSlugs
  }

  return {
    name: 'Strava',
    getQuartzComponents() {
      return [
        Head,
        Header,
        ...header,
        ...beforeBody,
        pageBody,
        DayPage,
        ...afterBody,
        ...sidebar,
        Footer,
      ]
    },
    async *emit(ctx, content, resources) {
      yield* emitAll(ctx, content, resources)
    },
    async *partialEmit(ctx, content, resources, changeEvents) {
      const touched = changeEvents.some(event => event.file && isTriathlon(event.file.data))
      if (!touched) return
      yield* emitAll(ctx, content, resources)
    },
  }
}

declare module 'vfile' {
  interface DataMap {
    stravaPayload: LoadedStravaPayload
    /** Activities linked to a TrainingPeaks workout; the workouts stay in the sealed calendar. */
    trainingPlannedActivities: string[]
    triathlonMaintenance: TriathlonMaintenance | null
    triathlonRenderData: TriathlonRenderData
  }
}
