import type { TriathlonCalendarCourse } from '../../../util/triathlon-calendar'
import type { TriathlonRenderData } from '../../triathlon/render-data'
import { CYCLING_DEFAULTS } from '../../../util/cycling-power-plan'
import { InlineMath } from '../../../util/math-text'
import { raceProjectionSpec } from '../../../util/race-projection'
import {
  DEFAULT_TIRE_PRESSURE_SELECTION,
  KG_PER_LB,
  tirePressureWeightFromKg,
  TIRE_PRESSURE_BIKES,
} from '../../../util/triathlon-tire-pressure'
import { courseFigure, profileDomain } from '../../triathlon/calendar/course'

export type BikeCourse = Pick<
  TriathlonCalendarCourse,
  'distanceM' | 'raceDistanceM' | 'elevationGainM' | 'laps' | 'aidM' | 'profile' | 'source'
> & {
  label: string
  date: string | null
  edition: number | null
  outline: string | null
  domain: [number, number]
  intensity: number
}

// The calendar's plotted distance spans the whole profile, including repeat laps.
// Send just the bike leg and a projected outline, without the calendar's other data.
function bikeCourses(data: TriathlonRenderData): BikeCourse[] {
  const calendar = data.calendar ?? data.calendars?.at(-1)
  return (calendar?.events ?? []).flatMap(event => {
    const bike = event.details?.course.find(leg => leg.leg === 'bike')
    if (!bike || bike.profile.length < 2 || !(bike.distanceM > 0)) return []
    const spec = raceProjectionSpec(event).legs.find(leg => leg.sport === 'bike')
    if (!spec) return []
    const { distanceM, raceDistanceM, elevationGainM, laps, aidM, profile, source } = bike
    const titleYear = bike.title.match(/\b20\d\d\b/)?.[0]
    return [
      {
        label: `${event.location.split(',')[0]} ${event.format}`.toLowerCase(),
        date: event.date,
        edition: bike.edition ?? (titleYear ? Number(titleYear) : null),
        outline: courseFigure([bike])?.legs[0]?.d ?? null,
        domain: profileDomain([bike]),
        intensity: spec.intensity,
        distanceM,
        raceDistanceM,
        elevationGainM,
        laps,
        aidM,
        profile,
        source,
      },
    ]
  })
}

const assumptions: {
  key: keyof typeof CYCLING_DEFAULTS
  label: string
  unit: string
  note?: string
}[] = [
  {
    key: 'headwindKph',
    label: 'headwind',
    unit: 'mph',
    note: '0 = still air. negative = tailwind. one speed for the whole route.',
  },
  {
    key: 'airDensity',
    label: 'air density',
    unit: 'kg/m³',
    note: 'drag ∝ density × CdA (drag area)',
  },
  { key: 'efficiencyPct', label: 'drivetrain efficiency', unit: '%' },
  { key: 'fullGradePct', label: 'full hill adjustment at', unit: '%' },
  { key: 'stopSeconds', label: 'stop per checkpoint', unit: 's' },
]

export const BikePlanPanel = ({ renderData }: { renderData?: TriathlonRenderData }) => {
  const courses = renderData ? bikeCourses(renderData) : []
  if (!courses.length)
    return (
      <section class="tri-bike-plan">
        <h2>cycling power</h2>
        <p>no bike profiles in the race calendar.</p>
      </section>
    )
  const ftp = renderData?.analytics.powerCurve.ftp
  const kg = renderData?.analytics.body.latestKg
  const { bike, bikeMassesLb } = DEFAULT_TIRE_PRESSURE_SELECTION
  const mass = kg ? kg + bikeMassesLb[bike] * KG_PER_LB : undefined
  const fields = [
    {
      key: 'watts',
      label: 'avg power W',
      value: ftp ? Math.round(ftp * courses[0].intensity) : '',
    },
    { key: 'timeS', label: 'bike split', value: '' },
    { key: 'hillPct', label: 'hills ±%', value: 10 },
    {
      key: 'massKg',
      label: 'total lb',
      value: mass ? tirePressureWeightFromKg(mass, 'lb').toFixed(1) : '',
    },
    { key: 'cda', label: 'CdA m²', value: '0.30' },
    { key: 'crr', label: 'Crr', value: '0.004' },
  ]
  return (
    <section
      class="tri-bike-plan"
      aria-labelledby="tri-bike-title"
      data-courses={JSON.stringify(courses)}
      data-ftp={ftp}
      data-mass-kg={mass}
    >
      <div class="tri-rw-head">
        <h2 id="tri-bike-title">cycling power</h2>
        <div
          class="tri-rw-eq"
          role="math"
          aria-label="Power at the wheel equals speed times the sum of gravity, rolling resistance and aerodynamic drag. Airspeed equals ground speed plus headwind."
        >
          <InlineMath
            className="tri-math"
            tex="\eta P = v\bigl[mg(\sin\theta + C_{\mathrm{rr}}\cos\theta) + \tfrac12\rho C_{\mathrm d}A\,u|u|\bigr]"
          />
          <InlineMath className="tri-math" tex="u = v + w" />
        </div>
      </div>
      <div class="tri-rw-controls">
        <table class="tri-hp-tally tri-rw-presets" aria-label="bike settings">
          <tbody>
            <tr>
              <th scope="row">course</th>
              <td id="tri-bike-course" data-label="bike course">
                {courses[0].label}
              </td>
            </tr>
            <tr>
              <th scope="row">solve for</th>
              <td id="tri-bike-solve" data-label="bike solve for">
                bike split
              </td>
            </tr>
          </tbody>
        </table>
        <div class="tri-rw-fields">
          {fields.map(({ key, label, value }) => (
            <label class="tri-rw-field" key={key}>
              <span>{label}</span>
              <input
                type="text"
                inputMode={key === 'timeS' ? 'text' : 'decimal'}
                value={value}
                data-bike-field={key}
                readOnly={key === 'timeS'}
                autocomplete="off"
                spellcheck={false}
              />
            </label>
          ))}
        </div>
        <details class="tri-bike-assumptions">
          <summary>
            model assumptions
            <span data-bike-custom hidden>
              {' '}
              · custom
            </span>
          </summary>
          <table class="tri-hp-tally tri-bike-conditions" aria-label="model assumptions">
            <tbody>
              {assumptions.map(({ key, label, unit, note }) => (
                <tr key={key}>
                  <th scope="row">
                    <div>
                      <label for={`bike-${key}`}>{label}</label>
                      <span id={`bike-${key}-note`}>{note}</span>
                    </div>
                  </th>
                  <td>
                    <span class="tri-rw-field">
                      <input
                        id={`bike-${key}`}
                        type="text"
                        inputMode={key === 'headwindKph' ? 'text' : 'decimal'}
                        data-bike-field={key}
                        value={CYCLING_DEFAULTS[key]}
                        autocomplete="off"
                        spellcheck={false}
                        aria-describedby={`bike-${key}-unit bike-${key}-note`}
                      />
                      <span id={`bike-${key}-unit`}>{unit}</span>
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div class="tri-bike-notes">
            <p>
              {ftp && 'starting watts = FTP × race intensity · '}
              mass = rider +{' '}
              {mass ? TIRE_PRESSURE_BIKES.find(item => item.id === bike)?.label : 'bike'} · Crr =
              rolling resistance
              <br />
              one steady speed per segment. the elevation samples can miss short climbs.
            </p>
            <button type="button" data-bike-reset>
              reset assumptions
            </button>
          </div>
        </details>
        <p class="tri-rw-status" role="status" />
      </div>
      <div class="tri-bike-output" />
    </section>
  )
}
