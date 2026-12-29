import { loadMapbox } from '../../scripts/mapbox-client'
import { DEFAULT_OVERVIEW_BOUNDS } from './model'

export interface MapboxFeature {
  properties?: Record<string, unknown>
}

export interface MapboxLayerEvent {
  features?: MapboxFeature[]
  point: { x: number; y: number }
}

export interface MapboxPointerEvent {
  lngLat: { lng: number; lat: number }
  point: { x: number; y: number }
}

export interface MapboxLayer {
  id: string
  type: string
  'source-layer'?: string
}

export interface MapboxSource {
  setData(data: unknown): void
}

export interface TriathlonMapboxMap {
  addLayer(layer: Record<string, unknown>, beforeId?: string): void
  addSource(id: string, source: Record<string, unknown>): void
  easeTo(options: { pitch: number; duration: number }): void
  fitBounds(
    bounds: [[number, number], [number, number]],
    options: {
      padding: number | { top: number; right: number; bottom: number; left: number }
      maxZoom: number
      duration: number
    },
  ): void
  getCanvas(): HTMLCanvasElement
  getLayer(id: string): unknown
  getSource(id: string): MapboxSource | undefined
  getStyle(): { layers?: MapboxLayer[] } | undefined
  on(type: 'mousemove' | 'click', layer: string, listener: (event: MapboxLayerEvent) => void): void
  on(type: 'mouseleave', layer: string, listener: () => void): void
  on(type: 'moveend', listener: () => void): void
  on(type: 'mousemove' | 'mouseout', listener: (event: MapboxPointerEvent) => void): void
  setLayoutProperty(layer: string, property: string, value: unknown): void
  once(type: 'idle' | 'load' | 'style.load', listener: () => void): void
  queryRenderedFeatures(options: { layers: string[] }): MapboxFeature[]
  removeLayer(id: string): void
  removeSource(id: string): void
  remove(): void
  resize(): void
  setPaintProperty(layer: string, property: string, value: unknown): void
  setStyle(style: string): void
  setTerrain(terrain: { source: string; exaggeration: number } | null): void
}

export interface MapboxMarker {
  setLngLat(location: [number, number]): MapboxMarker
  addTo(map: TriathlonMapboxMap): MapboxMarker
  remove(): void
}

interface MapboxLibrary {
  Marker: new (options: { element: HTMLElement; occludedOpacity: number }) => MapboxMarker
  Map: new (options: {
    container: HTMLElement
    style: string
    center?: [number, number]
    zoom?: number
    bounds?: [[number, number], [number, number]]
    fitBoundsOptions?: {
      padding: number | { top: number; right: number; bottom: number; left: number }
      maxZoom: number
    }
    attributionControl: boolean
    pitch: number
  }) => TriathlonMapboxMap
}

export const createMapboxScene = async (
  container: HTMLElement,
  style: string,
  threeDimensional: boolean,
  initialBounds: [[number, number], [number, number]] | null = DEFAULT_OVERVIEW_BOUNDS,
) => {
  const library: MapboxLibrary | null = await loadMapbox()
  if (!library) return null
  const map = new library.Map({
    container,
    style,
    bounds: initialBounds ?? DEFAULT_OVERVIEW_BOUNDS,
    fitBoundsOptions: { padding: 48, maxZoom: 13 },
    attributionControl: false,
    pitch: threeDimensional ? 55 : 0,
  })
  return { map, Marker: library.Marker }
}

export const createMapboxMap = async (
  ...args: Parameters<typeof createMapboxScene>
): Promise<TriathlonMapboxMap | null> => (await createMapboxScene(...args))?.map ?? null
