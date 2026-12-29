import type { StravaActivityDetail, StravaMapPoint } from '../../../plugins/stores/strava'
import type { DistanceSystem } from '../../../util/triathlon-presentation'
import type { MapboxMarker, TriathlonMapboxMap } from '../maps/mapbox'
import type { GeoFC } from '../maps/model'
import { applyMapElevation, applyMapTerrain } from '../../../util/mapbox-overlays'
import { activityCompareColor } from '../../../util/triathlon-card'
import { mapRoutePointAtDistance } from '../../../util/triathlon-map-route'
import { applyMonochromeMapPalette } from '../../scripts/mapbox-client'
import { createMapboxScene, type MapboxPointerEvent } from '../maps/mapbox'
import { fcBounds, gpsSegments, segmentFeatures } from '../maps/model'
import { el } from '../runtime/dom'
import {
  mapboxStyleUrl,
  readTriMap3d,
  readTriMapElevation,
  readTriMapStyle,
  readTriMapTheme,
  TRI_MAP_STYLE_EVENT,
  TRI_MAP_3D_EVENT,
  TRI_MAP_ELEVATION_EVENT,
} from '../runtime/preferences'

export interface ActivityComparisonMapController {
  setVisible(activityId: string, visible: boolean): void
  showCursors(distanceKm: number): void
  hideCursors(): void
  destroy(): void
}

interface ComparisonRoute {
  id: string
  index: number
  dash: readonly number[] | null
  segments: readonly (readonly StravaMapPoint[])[]
  startKm: number
  endKm: number
  cursor: HTMLElement
  marker: MapboxMarker | null
}

const ROUTE_DASHES: readonly (readonly number[] | null)[] = [
  null,
  [2.2, 1.1],
  [0.5, 1.1],
  [3.2, 0.9, 0.5, 0.9],
]

// Satellite imagery is dark, so it takes the raw series colour like the dark theme.
const routeColor = (route: ComparisonRoute): string =>
  activityCompareColor(
    route.index,
    readTriMapStyle() === 'satellite' ? 'dark' : readTriMapTheme() === 'dark' ? 'dark' : 'light',
  )

const routeSourceId = (route: ComparisonRoute): string => `tri-cmp-${route.id}`

const routeFeatures = (route: ComparisonRoute): GeoFC => ({
  type: 'FeatureCollection',
  features: segmentFeatures(route.segments),
})

export const mountActivityComparisonMap = (
  container: HTMLElement,
  activities: readonly StravaActivityDetail[],
  options: {
    unavailableText: string
    distance: DistanceSystem
    onScrub: (distanceKm: number) => void
    onLeave: () => void
  },
): ActivityComparisonMapController => {
  const routes: ComparisonRoute[] = activities.flatMap((activity, index) => {
    const segments = gpsSegments(activity)
    if (segments.length === 0) return []
    const distances = segments.flatMap(segment => segment.map(point => point.d))
    return [
      {
        id: `${activity.id}`,
        index,
        dash: ROUTE_DASHES[index % ROUTE_DASHES.length],
        segments,
        startKm: Math.min(...distances),
        endKm: Math.max(...distances),
        cursor: el('span', 'tri-route-map-cursor', undefined, { 'aria-hidden': 'true' }),
        marker: null,
      },
    ]
  })
  const hidden = new Set<string>()
  let map: TriathlonMapboxMap | null = null
  let ready = false
  let disposed = false
  let styleSequence = 0
  let cursorDistanceKm: number | null = null
  let scrubFrame = 0
  let pendingScrub: MapboxPointerEvent | null = null
  let pendingFit = false

  const casingColor = (): string =>
    readTriMapStyle() === 'satellite'
      ? '#fff9f3'
      : readTriMapTheme() === 'dark'
        ? '#100f0f'
        : '#fff9f3'

  // Reuse native markers so scrubbing doesn't repaint the GeoJSON map layers.
  const drawCursors = (): void => {
    for (const route of routes) {
      const point =
        ready &&
        cursorDistanceKm != null &&
        !hidden.has(route.id) &&
        cursorDistanceKm >= route.startKm &&
        cursorDistanceKm <= route.endKm
          ? mapRoutePointAtDistance(route.segments, cursorDistanceKm)
          : null
      if (point) route.marker?.setLngLat([point.lng, point.lat])
      route.cursor.style.visibility = point ? 'visible' : 'hidden'
    }
  }

  const installLayers = (): void => {
    const current = map
    if (!current) return
    const casing = casingColor()
    if (readTriMapStyle() === 'mono') applyMonochromeMapPalette(current, readTriMapTheme())
    applyMapTerrain(current, readTriMap3d(), readTriMapStyle(), readTriMapTheme())
    current.easeTo({ pitch: readTriMap3d() ? 55 : 0, duration: 0 })
    applyMapElevation(
      current,
      readTriMapElevation(),
      readTriMapStyle(),
      readTriMapTheme(),
      options.distance,
    )
    for (const route of routes) {
      const sourceId = routeSourceId(route)
      route.cursor.style.backgroundColor = routeColor(route)
      route.cursor.style.borderColor = casing
      if (!current.getSource(sourceId))
        current.addSource(sourceId, { type: 'geojson', data: routeFeatures(route) })
      if (!current.getLayer(`${sourceId}-casing`))
        current.addLayer({
          id: `${sourceId}-casing`,
          type: 'line',
          source: sourceId,
          layout: {
            'line-cap': 'round',
            'line-join': 'round',
            visibility: hidden.has(route.id) ? 'none' : 'visible',
          },
          paint: { 'line-color': casing, 'line-width': 4.6, 'line-opacity': 0.6 },
        })
      if (!current.getLayer(sourceId))
        current.addLayer({
          id: sourceId,
          type: 'line',
          source: sourceId,
          layout: {
            'line-cap': route.dash ? 'butt' : 'round',
            'line-join': 'round',
            visibility: hidden.has(route.id) ? 'none' : 'visible',
          },
          paint: {
            'line-color': routeColor(route),
            'line-width': 2.4,
            ...(route.dash ? { 'line-dasharray': route.dash } : {}),
          },
        })
    }
    ready = true
    drawCursors()
  }

  const nearestDistanceKm = (event: MapboxPointerEvent): number | null => {
    const scale = Math.cos((event.lngLat.lat * Math.PI) / 180)
    let nearest: number | null = null
    let nearestSquared = Infinity
    for (const route of routes) {
      if (hidden.has(route.id)) continue
      for (const segment of route.segments)
        for (const point of segment) {
          const dx = (point.lng - event.lngLat.lng) * scale
          const dy = point.lat - event.lngLat.lat
          const squared = dx * dx + dy * dy
          if (squared >= nearestSquared) continue
          nearestSquared = squared
          nearest = point.d
        }
    }
    return nearest
  }

  const onPointerMove = (event: MapboxPointerEvent): void => {
    pendingScrub = event
    if (scrubFrame) return
    scrubFrame = window.requestAnimationFrame(() => {
      scrubFrame = 0
      const latest = pendingScrub
      pendingScrub = null
      if (!latest || disposed) return
      const distanceKm = nearestDistanceKm(latest)
      if (distanceKm != null) options.onScrub(distanceKm)
    })
  }

  const onPointerOut = (): void => {
    pendingScrub = null
    options.onLeave()
  }

  const applyStyle = (): void => {
    const current = map
    if (!current) return
    const sequence = ++styleSequence
    ready = false
    drawCursors()
    current.setStyle(mapboxStyleUrl(readTriMapStyle(), readTriMapTheme()))
    current.once('style.load', () => {
      if (disposed || sequence !== styleSequence) return
      installLayers()
    })
  }

  const fitRoutes = (): void => {
    const current = map
    const bounds = fcBounds({
      type: 'FeatureCollection',
      features: routes.flatMap(route => routeFeatures(route).features),
    })
    if (!current || !bounds) return
    if (container.clientWidth === 0 || container.clientHeight === 0) {
      pendingFit = true
      return
    }
    pendingFit = false
    current.fitBounds(bounds, { padding: 32, maxZoom: 15, duration: 0 })
  }

  const onThemeChange = (): void => {
    if (readTriMapStyle() !== 'satellite') applyStyle()
  }
  const onTerrainChange = (): void => {
    if (!map || !ready) return
    const enabled = readTriMap3d()
    applyMapTerrain(map, enabled, readTriMapStyle(), readTriMapTheme())
    map.easeTo({
      pitch: enabled ? 55 : 0,
      duration: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 240,
    })
  }
  const onElevationChange = (): void => {
    if (map && ready)
      applyMapElevation(
        map,
        readTriMapElevation(),
        readTriMapStyle(),
        readTriMapTheme(),
        options.distance,
      )
  }
  const observer = new ResizeObserver(() => {
    map?.resize()
    if (pendingFit) fitRoutes()
  })
  observer.observe(container)
  window.addEventListener(TRI_MAP_STYLE_EVENT, applyStyle)
  window.addEventListener(TRI_MAP_3D_EVENT, onTerrainChange)
  window.addEventListener(TRI_MAP_ELEVATION_EVENT, onElevationChange)
  document.addEventListener('themechange', onThemeChange)

  void createMapboxScene(
    container,
    mapboxStyleUrl(readTriMapStyle(), readTriMapTheme()),
    readTriMap3d(),
  ).then(scene => {
    if (disposed) {
      scene?.map.remove()
      return
    }
    if (!scene) {
      container.classList.add('tri-compare-map--down')
      container.textContent = options.unavailableText
      return
    }
    map = scene.map
    for (const route of routes) {
      const start = route.segments[0][0]
      route.marker = new scene.Marker({ element: route.cursor, occludedOpacity: 0 })
        .setLngLat([start.lng, start.lat])
        .addTo(map)
    }
    map.on('mousemove', onPointerMove)
    map.on('mouseout', onPointerOut)
    map.once('load', () => {
      if (disposed) return
      installLayers()
      fitRoutes()
    })
  })

  return {
    setVisible: (activityId, visible) => {
      if (visible) hidden.delete(activityId)
      else hidden.add(activityId)
      const current = map
      const route = routes.find(candidate => candidate.id === activityId)
      if (ready && current && route) {
        const sourceId = routeSourceId(route)
        const visibility = visible ? 'visible' : 'none'
        current.setLayoutProperty(sourceId, 'visibility', visibility)
        current.setLayoutProperty(`${sourceId}-casing`, 'visibility', visibility)
      }
      drawCursors()
    },
    showCursors: distanceKm => {
      cursorDistanceKm = distanceKm
      drawCursors()
    },
    hideCursors: () => {
      cursorDistanceKm = null
      drawCursors()
    },
    destroy: () => {
      disposed = true
      observer.disconnect()
      window.removeEventListener(TRI_MAP_STYLE_EVENT, applyStyle)
      window.removeEventListener(TRI_MAP_3D_EVENT, onTerrainChange)
      window.removeEventListener(TRI_MAP_ELEVATION_EVENT, onElevationChange)
      document.removeEventListener('themechange', onThemeChange)
      if (scrubFrame) window.cancelAnimationFrame(scrubFrame)
      for (const route of routes) route.marker?.remove()
      map?.remove()
      map = null
      ready = false
    },
  }
}
