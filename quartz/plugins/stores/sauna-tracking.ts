export type SaunaCooldown = 'natural' | 'cold plunge'
export type SaunaPhase = 'hot sauna' | 'cold plunge' | 'break'

import { SAUNA_LOCATIONS, type SaunaLocation } from '../../util/sauna-locations'

export { SAUNA_LOCATIONS, type SaunaLocation }

const parseSaunaLocation = (value: string | undefined): SaunaLocation | null => {
  const name = value?.trim().replace(/\s+/g, ' ')
  if (!name) return null
  const known = SAUNA_LOCATIONS.find(location => location.name.toLowerCase() === name.toLowerCase())
  return known ? { ...known } : { name, latitude: null, longitude: null }
}

export interface ManualSaunaEntry {
  id: string
  stravaActivityId: string | null
  garminActivityId: number | null
  title: string | null
  location?: SaunaLocation | null
  date: string
  time: string
  durationS: number
  temperatureC: number
  humidityPct: number
  cooldown: SaunaCooldown
  lapPhases?: SaunaPhase[]
  heatTrainingLoad: number | null
}

type Overrides = Partial<
  Pick<
    ManualSaunaEntry,
    | 'title'
    | 'temperatureC'
    | 'humidityPct'
    | 'cooldown'
    | 'location'
    | 'lapPhases'
    | 'heatTrainingLoad'
  >
>
export type SaunaTrackingEntry =
  | ManualSaunaEntry
  | (Overrides & { id: string; stravaActivityId: string; garminActivityId: number | null })

const MANUAL_ACTIVITY_ID_OFFSET = 8_000_000_000_000
const parseSaunaDuration = (value: string): number | null => {
  const match = /^(\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes)$/i.exec(value.trim())
  if (!match) return null
  const seconds = Number(match[1]) * 60
  return Number.isSafeInteger(seconds) && seconds > 0 ? seconds : null
}

export const parseSaunaTemperatureC = (value: string): number | null => {
  const match = /^(-?\d+(?:\.\d+)?)\s*°?\s*([fc])$/i.exec(value.trim())
  if (!match) return null
  const temperature = Number(match[1])
  if (!Number.isFinite(temperature)) return null
  const celsius = match[2].toLowerCase() === 'f' ? ((temperature - 32) * 5) / 9 : temperature
  return Math.round(celsius * 1_000) / 1_000
}

export const manualSaunaActivityId = (date: string, time: string): string =>
  String(MANUAL_ACTIVITY_ID_OFFSET + Number(`${date.replaceAll('-', '')}${time.replace(':', '')}`))

export function parseSauna(
  body: Readonly<Record<string, string>>,
  stravaActivityId: string | null | undefined,
  garminActivityId: number | null | undefined,
): SaunaTrackingEntry | null {
  const linked = body.sauna != null
  if (!linked && body.activity?.toLowerCase() !== 'sauna') return null
  if (stravaActivityId === undefined || garminActivityId === undefined) return null
  const title = body.title?.trim() || null
  const location = parseSaunaLocation(body.location)
  const temperatureC = parseSaunaTemperatureC(body.temperature ?? '')
  const humidity = /^(\d+(?:\.\d+)?)\s*%$/.exec(body.humidity ?? '')
  const humidityPct = humidity ? Number(humidity[1]) : null
  const cooldown = body.cooldown?.toLowerCase()
  const heatTrainingLoad = body.htl == null || body.htl === '' ? null : Number(body.htl)
  if (
    (body.temperature != null && temperatureC == null) ||
    (body.humidity != null && (humidityPct == null || humidityPct > 100)) ||
    (cooldown != null && cooldown !== 'natural' && cooldown !== 'cold plunge') ||
    (heatTrainingLoad != null && (!Number.isFinite(heatTrainingLoad) || heatTrainingLoad < 0))
  )
    return null
  const lapPhases: SaunaPhase[] = []
  for (const value of body['lap-phases']?.split('|') ?? []) {
    const phase = value.trim().toLowerCase()
    if (phase !== 'hot sauna' && phase !== 'cold plunge' && phase !== 'break') return null
    lapPhases.push(phase)
  }
  if (linked) {
    if (!stravaActivityId || body.activity != null || body.strava != null) return null
    const fields: Overrides = {}
    if (title) fields.title = title
    if (location) fields.location = location
    if (temperatureC != null) fields.temperatureC = temperatureC
    if (humidityPct != null) fields.humidityPct = humidityPct
    if (cooldown) fields.cooldown = cooldown
    if (heatTrainingLoad != null) fields.heatTrainingLoad = heatTrainingLoad
    if (lapPhases.length) fields.lapPhases = lapPhases
    if (!Object.keys(fields).length && !garminActivityId) return null
    return { id: stravaActivityId, stravaActivityId, garminActivityId, ...fields }
  }
  const date = body.date?.slice(0, 10)
  const time = body.time
  const durationS = parseSaunaDuration(body.duration ?? '')
  if (
    !date ||
    !/^\d{2}:\d{2}$/.test(time ?? '') ||
    Number(time.slice(0, 2)) > 23 ||
    Number(time.slice(3, 5)) > 59 ||
    durationS == null ||
    temperatureC == null ||
    humidityPct == null ||
    !cooldown
  )
    return null
  return {
    id: manualSaunaActivityId(date, time),
    stravaActivityId,
    garminActivityId,
    title,
    location,
    date,
    time,
    durationS,
    temperatureC,
    humidityPct,
    cooldown,
    ...(lapPhases.length > 0 ? { lapPhases } : {}),
    heatTrainingLoad,
  }
}
