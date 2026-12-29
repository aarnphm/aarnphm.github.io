import { useLayoutEffect, useRef, useState } from 'preact/hooks'
import type { BikeCourse } from '../../pages/triathlon-panels/bike-plan'
import { cyclingElapsedAt, type CyclingPlan } from '../../../util/cycling-power-plan'
import { formatDurationClock } from '../../../util/triathlon-calculator'
import { highParkUnits } from '../../pages/triathlon-panels/high-park-laps/fields'
import { profilePaths } from '../calendar/course'

interface Props {
  course: BikeCourse
  plan: CyclingPlan
  ftp: number | null
  imperial: boolean
}

export const BikeProfile = ({ course, plan, ftp, imperial }: Props) => {
  const [positionM, setPositionM] = useState(0)
  const route = useRef<SVGPathElement>(null)
  const pin = useRef<SVGCircleElement>(null)
  const { segments, splits } = plan
  const unit = highParkUnits(imperial)
  const distance = (m: number) => unit.km(m / 1000).toFixed(1)
  const length = (m: number) => `${distance(m)} ${unit.distance}`
  const speed = (m: number, s: number) => `${unit.kmh((m * 3.6) / s).toFixed(1)} ${unit.speed}`
  const height = (m: number) => `${Math.round(unit.m(m))} ${unit.climb}`
  const profile = profilePaths(course.profile, course.domain)
  const sampledGain = segments.reduce(
    (gain, s) => gain + Math.max(0, s.grade * (s.endM - s.startM)),
    0,
  )
  const index = segments.findIndex(s => positionM <= s.endM)
  const section = segments[index]
  const progress = (positionM - section.startM) / (section.endM - section.startM)
  const marker = mToPct(positionM)
  useLayoutEffect(() => {
    const path = route.current
    if (!path || !pin.current) return
    const point = path.getPointAtLength((marker / 100) * path.getTotalLength())
    pin.current.setAttribute('cx', String(point.x))
    pin.current.setAttribute('cy', String(point.y))
  }, [course.outline, marker])

  function mToPct(m: number) {
    return (m / course.distanceM) * 100
  }
  const grade = `${section.grade > 0 ? '+' : ''}${(section.grade * 100).toFixed(1)}%`
  const target = `${Math.round(section.watts)} W`
  const sample = [
    length(positionM),
    height(course.profile[index] + progress * (course.profile[index + 1] - course.profile[index])),
    grade,
    target,
    speed(section.endM - section.startM, section.timeS),
    formatDurationClock(cyclingElapsedAt(plan, positionM)),
  ]
  const station = (i: number) => {
    if (i === splits.length - 1) return 'finish'
    if (course.aidM.length) return `aid ${i + 1}`
    return course.laps ? `lap ${i + 1}` : `${i + 1}/4`
  }
  const source = new URL(course.source).hostname.replace(/^www\./, '').split('.')[0]
  const time = formatDurationClock(plan.timeS)
  const checkpoints = splits.map(s => s.endM)
  const active = checkpoints.findIndex(end => positionM <= end)
  return (
    <>
      <div class="tri-bike-facts">
        <div>
          <a href={course.source} target="_blank" rel="noopener noreferrer">
            {source} · {course.edition ? `${course.edition} route` : 'route'}
          </a>
          {course.date && <time dateTime={course.date}>race {course.date}</time>}
          <span>
            {length(course.distanceM)}
            {course.raceDistanceM != null &&
              course.raceDistanceM !== course.distanceM &&
              ` (race: ${length(course.raceDistanceM)})`}
          </span>
          <span>
            gain: {course.elevationGainM != null && `${height(course.elevationGainM)} route · `}
            {height(sampledGain)} modeled
          </span>
        </div>
        <div aria-live="polite">
          <span>est. {time}</span>
          {plan.timeS > plan.movingTimeS && (
            <span>{formatDurationClock(plan.timeS - plan.movingTimeS)} stopped</span>
          )}
          <span>{speed(course.distanceM, plan.timeS)}</span>
          {ftp && <span>{Math.round((100 * plan.watts) / ftp)}% FTP</span>}
          <span>{Math.round((plan.movingTimeS * plan.watts) / 1000)} kJ</span>
        </div>
      </div>
      <div class="tri-bike-projection">
        <figure class="tri-bike-profile">
          <div class="tri-bike-drawing">
            {course.outline && (
              <svg
                class="tri-calendar-route tri-bike-map"
                viewBox="0 0 100 100"
                role="img"
                aria-label={course.label + ' bike route'}
              >
                <path ref={route} d={course.outline} />
                <circle ref={pin} r="2.6" />
              </svg>
            )}
            {profile && (
              <div class="tri-bike-plot">
                <svg
                  viewBox="0 0 100 20"
                  preserveAspectRatio="none"
                  role="img"
                  aria-label="elevation by distance"
                >
                  <path class="tri-calendar-profile-area" d={profile.area} />
                  <path class="tri-calendar-profile-line" d={profile.line} />
                  {checkpoints.slice(0, -1).map(end => (
                    <line
                      key={end}
                      class="tri-bike-split-mark"
                      x1={mToPct(end)}
                      x2={mToPct(end)}
                      y1="0"
                      y2="20"
                    />
                  ))}
                  <line class="tri-bike-pin" x1={marker} x2={marker} y1="0" y2="20" />
                  <line class="tri-bike-handle" x1={marker} x2={marker} y1="20" y2="20" />
                </svg>
                <input
                  type="range"
                  min="0"
                  max={1000}
                  step="1"
                  value={Math.round(marker * 10)}
                  aria-label="inspect bike course"
                  aria-valuetext={sample.join(', ')}
                  onInput={event =>
                    setPositionM((event.currentTarget.valueAsNumber / 1000) * course.distanceM)
                  }
                  onPointerMove={event => {
                    if (event.pointerType === 'touch' || event.buttons) return
                    const box = event.currentTarget.getBoundingClientRect()
                    const fraction = Math.max(
                      0,
                      Math.min(1, (event.clientX - box.left) / box.width),
                    )
                    setPositionM(fraction * course.distanceM)
                  }}
                />
              </div>
            )}
          </div>
          <figcaption>
            {sample.map((text, i) => (
              <span key={i}>{text}</span>
            ))}
          </figcaption>
        </figure>
        <table class="tri-bike-checkpoints" aria-label="estimated bike splits">
          <thead>
            <tr>
              <th scope="col">to</th>
              <th scope="col">{unit.distance}</th>
              <th scope="col">avg W</th>
              <th scope="col">split</th>
              <th scope="col">elapsed</th>
            </tr>
          </thead>
          <tbody>
            {splits.map((s, i) => (
              <tr
                key={s.endM}
                onClick={() => setPositionM(s.endM)}
                aria-current={i === active ? 'step' : undefined}
              >
                <th scope="row">
                  <button type="button" aria-label={'inspect ' + station(i)}>
                    {station(i)}
                  </button>
                </th>
                <td>{distance(s.endM)}</td>
                <td>{Math.round(s.watts)}</td>
                <td>{formatDurationClock(s.timeS)}</td>
                <td>{formatDurationClock(s.elapsedS)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}
