import type { ActivitySauna } from './activity-types'
import type { RawStravaActivity } from './raw-and-kinds'
import { parseSaunaTemperatureC, SAUNA_LOCATIONS } from '../tracking'

export function stravaSauna(activity: RawStravaActivity, description = ''): ActivitySauna | null {
  if (
    !['Workout', 'PhysicalTherapy', 'Physiotherapy', 'Yoga'].includes(activity.sportType) ||
    activity.distance > 100 ||
    !(activity.elapsedTime > 0)
  )
    return null

  const text = activity.name + '\n' + description
  const othership = /\bothership\b/i.test(text)
  const freeFlow =
    /\b(?:lively[ -]?)?free[ -]?flow\b/i.test(activity.name) ||
    /#(?:lively)?freeflow\b/i.test(description)
  const tag = /(?:^|avec\s+|[@#]\s*)othership\b/im.test(text)
  const htl = /\bHTL\s*[:=]?\s*(\d+(?:[.,]\d+)?)\b(?![.,]\d)/i.exec(text)
  if (!freeFlow && !tag && !(othership && htl) && !/\b(?:sauna|passive heat)\b/i.test(text))
    return null

  // CORE exports include the initial body temperature before the room reading.
  const air = /(-?\d+(?:[.,]\d+)?\s*°?\s*[FC])\s+(?:Air temperature|Température de l['’]air)/i.exec(
    text,
  )
  const humidity = /(\d+(?:[.,]\d+)?)\s*%\s*(?:Relative humidity|Humidité relative)/i.exec(text)
  const humidityPct = Number(humidity?.[1].replace(',', '.'))
  const load = Number(htl?.[1].replace(',', '.'))
  const location =
    othership || freeFlow
      ? SAUNA_LOCATIONS.find(
          place =>
            place.name ===
            (/\byorkville\b/i.test(text) ? 'Othership Yorkville' : 'Othership Adelaide'),
        )
      : null
  return {
    time: activity.startDateLocal.slice(11, 16),
    location: location ?? null,
    temperatureC: air ? parseSaunaTemperatureC(air[1].replace(',', '.')) : null,
    humidityPct: humidityPct <= 100 ? humidityPct : null,
    cooldown: /cold plunge|cold shower|bain froid|douche froide/i.test(text)
      ? 'cold plunge'
      : /natural cool-?down|refroidissement naturel/i.test(text)
        ? 'natural'
        : null,
    heatTrainingLoad: load <= 10 ? load : null,
    heartRateSource: null,
    source: 'strava',
  }
}
