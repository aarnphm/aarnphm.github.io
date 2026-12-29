import type { StravaActivityDetail, StravaMapPoint } from '../../plugins/stores/strava'
import type { TriNodeFactory } from './construction-contracts'
import { activityGpsSegments, clipMapRoute, mapRoutePointAtDistance } from '../triathlon-map-route'

// Fit once to the entire GPS track. Chart samples supply distances, not the bends between them.
export function activityRouteDrawing(detail: StravaActivityDetail) {
  const segments = activityGpsSegments(detail)
  if (!segments.length) return null
  // Virtual distance can nearly stall while GPS keeps moving along a straight.
  // The chart retains recorded lap endpoints even when map simplification drops them.
  const fixes = detail.virtual ? new Map(detail.route.map(p => [p.d, p])) : null
  const points = segments.flat()
  const lats = points.map(p => p.lat)
  const lngs = points.map(p => p.lng)
  const north = Math.max(...lats)
  const south = Math.min(...lats)
  const east = Math.max(...lngs)
  const west = Math.min(...lngs)
  const centerLat = (north + south) / 2
  const centerLng = (east + west) / 2
  const cosLat = Math.cos((centerLat * Math.PI) / 180)
  const scale = 88 / (Math.max((east - west) * cosLat, north - south) || 1)
  const project = (p: StravaMapPoint) => ({
    x: (50 + (p.lng - centerLng) * cosLat * scale).toFixed(2),
    y: (50 + (centerLat - p.lat) * scale).toFixed(2),
  })
  const path = (tracks: typeof segments) =>
    tracks
      .map(track =>
        track
          .map((p, i) => {
            const { x, y } = project(p)
            return `${i ? 'L' : 'M'} ${x} ${y}`
          })
          .join(' '),
      )
      .join(' ')
  return {
    path: () => path(segments),
    rangePath: (startKm: number, endKm: number) => {
      if (endKm <= startKm) return ''
      const tracks = clipMapRoute(segments, startKm, endKm)
      for (const track of tracks) {
        const last = track.length - 1
        if (track[0].d === startKm) track[0] = fixes?.get(startKm) ?? track[0]
        if (track[last].d === endKm) track[last] = fixes?.get(endKm) ?? track[last]
      }
      return path(tracks)
    },
    pointAt: (distanceKm: number) => {
      const point = fixes?.get(distanceKm) ?? mapRoutePointAtDistance(segments, distanceKm)
      return point && project(point)
    },
  }
}

export const buildRoute = <N>(f: TriNodeFactory<N>, detail: StravaActivityDetail): N => {
  const fig = f.svg('svg', {
    class: 'tri-route',
    viewBox: '0 0 100 100',
    preserveAspectRatio: 'xMidYMid meet',
  })
  const drawing = activityRouteDrawing(detail)
  f.add(fig, f.svg('path', { d: drawing?.path() ?? '', class: 'tri-route-path' }))
  f.add(fig, f.svg('path', { d: '', class: 'tri-route-selected' }))
  f.add(fig, f.svg('circle', { class: 'tri-route-cursor', cx: -10, cy: -10, r: 2.6 }))
  return fig
}
