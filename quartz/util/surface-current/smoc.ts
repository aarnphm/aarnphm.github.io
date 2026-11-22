import type { SurfaceCurrentCell, SurfaceCurrentField, SurfaceCurrentSource } from './types'
import { isRecord } from '../type-guards'
import {
  HOUR_MS,
  MAX_CELL_DISTANCE_M,
  MAX_CELLS,
  MAX_SPEED_MPS,
  numberIn,
  smocSourceUrlIsValid,
} from './validation'

/**
 * Copernicus Marine SMOC (Météo-France, doi:10.48670/moi-00017) through Open-Meteo's marine API.
 * Total surface current: ocean circulation + tides + wave Stokes drift, 1/12° grid, hourly.
 * Open-Meteo snaps each requested coordinate to a grid cell; `cell_selection=sea` moves a
 * coastal coordinate to the nearest wet cell, which can sit kilometres offshore.
 */
const ENDPOINT = 'https://marine-api.open-meteo.com/v1/marine'
const GRID_DEG = 1 / 12
const HOURLY = [
  'ocean_current_velocity',
  'ocean_current_direction',
  'sea_surface_temperature',
  'wave_height',
] as const

/** NOAA LOOFS covers Lake Ontario; everything else goes to the global ocean model. */
const LAKE_ONTARIO = { south: 43.1, north: 44.35, west: -80, east: -75.85 }

export function surfaceCurrentSourceForRoute(
  latlng: readonly [number, number][],
): SurfaceCurrentSource[] {
  const inLake = latlng.some(
    ([latitude, longitude]) =>
      latitude >= LAKE_ONTARIO.south &&
      latitude <= LAKE_ONTARIO.north &&
      longitude >= LAKE_ONTARIO.west &&
      longitude <= LAKE_ONTARIO.east,
  )
  return inLake ? ['noaa-loofs'] : ['copernicus-smoc']
}

const cellCenter = (value: number): number =>
  Math.round((Math.floor(value / GRID_DEG) + 0.5) * GRID_DEG * 1e5) / 1e5

const pointKey = (latitude: number, longitude: number): string =>
  `${cellCenter(latitude)},${cellCenter(longitude)}`

export function distanceM(
  latitude: number,
  longitude: number,
  otherLatitude: number,
  otherLongitude: number,
): number {
  const rad = Math.PI / 180
  const dLat = (otherLatitude - latitude) * rad,
    dLon = (otherLongitude - longitude) * rad
  const h =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(latitude * rad) * Math.cos(otherLatitude * rad) * Math.sin(dLon / 2) ** 2
  return 2 * 6_371_008.8 * Math.asin(Math.min(1, Math.sqrt(h)))
}

/** Grid-cell centres the route passes through, in route order; null when the route spans too many. */
export function smocQueryPoints(
  latlng: readonly [number, number][],
): { latitude: number; longitude: number }[] | null {
  const points = new Map<string, { latitude: number; longitude: number }>()
  for (const [latitude, longitude] of latlng) {
    if (!numberIn(latitude, -90, 90) || !numberIn(longitude, -180, 180)) continue
    const key = pointKey(latitude, longitude)
    if (!points.has(key))
      points.set(key, { latitude: cellCenter(latitude), longitude: cellCenter(longitude) })
  }
  return points.size === 0 || points.size > MAX_CELLS ? null : [...points.values()]
}

export function smocRequestUrl(
  points: readonly { latitude: number; longitude: number }[],
  firstHourMs: number,
  lastHourMs: number,
): string {
  const hour = (ms: number) => new Date(ms).toISOString().slice(0, 16)
  return `${ENDPOINT}?${[
    ['latitude', points.map(point => point.latitude.toFixed(5)).join(',')],
    ['longitude', points.map(point => point.longitude.toFixed(5)).join(',')],
    ['hourly', HOURLY.join(',')],
    ['wind_speed_unit', 'ms'],
    ['timezone', 'GMT'],
    ['cell_selection', 'sea'],
    ['start_hour', hour(firstHourMs)],
    ['end_hour', hour(lastHourMs)],
  ]
    .map(([key, value]) => `${key}=${value}`)
    .join('&')}`
}

interface CellSeries {
  hours: Map<number, number>
  speed: unknown[]
  direction: unknown[]
  temperature: unknown[]
  wave: unknown[]
}

function parseLocation(
  value: unknown,
): (CellSeries & { latitude: number; longitude: number }) | null {
  if (
    !isRecord(value) ||
    !numberIn(value.latitude, -90, 90) ||
    !numberIn(value.longitude, -180, 180) ||
    !isRecord(value.hourly) ||
    !isRecord(value.hourly_units) ||
    value.hourly_units.ocean_current_velocity !== 'm/s' ||
    !Array.isArray(value.hourly.time)
  )
    return null
  const { time, ocean_current_velocity, ocean_current_direction } = value.hourly
  const { sea_surface_temperature, wave_height } = value.hourly
  const series = [
    ocean_current_velocity,
    ocean_current_direction,
    sea_surface_temperature,
    wave_height,
  ]
  if (series.some(item => !Array.isArray(item) || item.length !== time.length)) return null
  const hours = new Map<number, number>()
  for (const [index, raw] of time.entries()) {
    if (typeof raw !== 'string' || !/^\d{4}-\d{2}-\d{2}T\d{2}:00$/.test(raw)) return null
    hours.set(Date.parse(`${raw}:00Z`), index)
  }
  return {
    latitude: value.latitude,
    longitude: value.longitude,
    hours,
    speed: ocean_current_velocity as unknown[],
    direction: ocean_current_direction as unknown[],
    temperature: sea_surface_temperature as unknown[],
    wave: wave_height as unknown[],
  }
}

const mean = (values: readonly number[]): number | null =>
  values.length === 0
    ? null
    : Math.round((values.reduce((sum, value) => sum + value, 0) / values.length) * 100) / 100

/**
 * Turns an Open-Meteo marine response into hourly vector fields keyed by sea-cell element.
 * Elements are the distinct sea cells Open-Meteo chose, in first-seen route order.
 */
export function parseSmocResponse(input: {
  text: string
  sourceUrl: string
  points: readonly { latitude: number; longitude: number }[]
  latlng: readonly [number, number][]
  firstHourMs: number
  lastHourMs: number
}): {
  cells: SurfaceCurrentCell[]
  fields: SurfaceCurrentField[]
  locate: (latitude: number, longitude: number) => number | null
  waterTemperatureC: number | null
  waveHeightM: number | null
} | null {
  if (!smocSourceUrlIsValid(input.sourceUrl)) return null
  let value: unknown
  try {
    value = JSON.parse(input.text)
  } catch {
    return null
  }
  const locations = Array.isArray(value) ? value : [value]
  if (locations.length !== input.points.length) return null
  const series: CellSeries[] = [],
    centres: { latitude: number; longitude: number }[] = []
  const pointElement = new Map<string, number>()
  for (const [index, raw] of locations.entries()) {
    const location = parseLocation(raw)
    if (!location) return null
    let element = centres.findIndex(
      cell => cell.latitude === location.latitude && cell.longitude === location.longitude,
    )
    if (element === -1) {
      element = centres.length
      centres.push({ latitude: location.latitude, longitude: location.longitude })
      series.push(location)
    }
    const point = input.points[index]
    pointElement.set(pointKey(point.latitude, point.longitude), element)
  }
  const locate = (latitude: number, longitude: number): number | null => {
    if (!numberIn(latitude, -90, 90) || !numberIn(longitude, -180, 180)) return null
    const element = pointElement.get(pointKey(latitude, longitude))
    if (element === undefined) return null
    const cell = centres[element]
    return distanceM(latitude, longitude, cell.latitude, cell.longitude) <= MAX_CELL_DISTANCE_M
      ? element
      : null
  }
  const offsets = centres.map(() => 0),
    used = new Set<number>()
  for (const [latitude, longitude] of input.latlng) {
    if (!numberIn(latitude, -90, 90) || !numberIn(longitude, -180, 180)) continue
    const element = pointElement.get(pointKey(latitude, longitude))
    if (element === undefined) continue
    const cell = centres[element]
    const offset = distanceM(latitude, longitude, cell.latitude, cell.longitude)
    offsets[element] = Math.max(offsets[element], Math.round(offset))
    if (offset <= MAX_CELL_DISTANCE_M) used.add(element)
  }
  const fields: SurfaceCurrentField[] = [],
    temperatures: number[] = [],
    waves: number[] = []
  for (let hourMs = input.firstHourMs; hourMs <= input.lastHourMs; hourMs += HOUR_MS) {
    const elements: SurfaceCurrentField['elements'] = new Map()
    for (const [element, cell] of series.entries()) {
      const index = cell.hours.get(hourMs)
      if (index === undefined) continue
      const speed = cell.speed[index],
        heading = cell.direction[index]
      if (numberIn(speed, 0, MAX_SPEED_MPS) && numberIn(heading, 0, 360)) {
        const radians = (heading * Math.PI) / 180
        elements.set(element, {
          uMps: speed * Math.sin(radians),
          vMps: speed * Math.cos(radians),
          wet: true,
        })
      } else elements.set(element, { uMps: 0, vMps: 0, wet: false })
      if (!used.has(element)) continue
      const temperature = cell.temperature[index],
        wave = cell.wave[index]
      if (numberIn(temperature, -5, 45)) temperatures.push(temperature)
      if (numberIn(wave, 0, 30)) waves.push(wave)
    }
    if (elements.size > 0)
      fields.push({
        validTime: new Date(hourMs).toISOString(),
        cycleTime: null,
        sourceUrl: input.sourceUrl,
        elements,
      })
  }
  return {
    cells: centres.map((cell, element) => ({
      element,
      latitude: cell.latitude,
      longitude: cell.longitude,
      distanceM: offsets[element],
    })),
    fields,
    locate,
    waterTemperatureC: mean(temperatures),
    waveHeightM: mean(waves),
  }
}
