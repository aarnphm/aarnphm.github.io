/** Models the sync can sample: NOAA LOOFS for Lake Ontario, Copernicus SMOC (via Open-Meteo) for the ocean. */
export type SurfaceCurrentSource = 'noaa-loofs' | 'copernicus-smoc'

export type SurfaceCurrentSpatialModel = 'containing-element' | 'nearest-sea-cell'

export interface SurfaceCurrentSample {
  elapsedS: number
  speedMps: number | null
  directionDeg: number | null
  uMps: number | null
  vMps: number | null
  element: number | null
  validTime: string | null
  /** Model run time. LOOFS reports it; Open-Meteo does not, so SMOC samples keep null. */
  cycleTime: string | null
  sourceUrl: string | null
}

/** One SMOC grid cell the route was sampled from, with its worst offset from the recorded track. */
export interface SurfaceCurrentCell {
  element: number
  latitude: number
  longitude: number
  distanceM: number
}

export interface SurfaceCurrentEstimate {
  source: SurfaceCurrentSource
  sourceKind: 'modeled'
  formulaId: 'garden-surface-current-v1'
  formulaVersion: 1
  activityId: string
  routeFingerprint: string
  start: string
  end: string
  computedAt: number
  summary: {
    averageSpeedMps: number | null
    averageDirectionDeg: number | null
    coveragePct: number
    coveredDurationS: number
    elapsedDurationS: number
    /** Mean modeled sea surface temperature over the swim hours (SMOC only). */
    waterTemperatureC?: number | null
    /** Mean modeled significant wave height over the swim hours (SMOC only). */
    waveHeightM?: number | null
  }
  samples: SurfaceCurrentSample[]
  spatialSamplingModel: SurfaceCurrentSpatialModel
  temporalSamplingModel: 'hourly-linear-vector'
  layer: 0
  cells?: SurfaceCurrentCell[]
}

/** Grid coordinates stay in the cache: the client analysis guard rejects location keys. */
export type PublicSurfaceCurrentCell = Omit<SurfaceCurrentCell, 'latitude' | 'longitude'>

export type PublicSurfaceCurrentEstimate = Omit<
  SurfaceCurrentEstimate,
  'routeFingerprint' | 'cells'
> & { cells?: PublicSurfaceCurrentCell[] }

export interface SurfaceCurrentMesh {
  latitudes: number[]
  longitudes: number[]
  triangles: [number, number, number][]
}

export interface SurfaceCurrentField {
  validTime: string
  cycleTime: string | null
  sourceUrl: string
  elements: Map<number, { uMps: number; vMps: number; wet: boolean }>
}
