import assert from 'node:assert/strict'
import test from 'node:test'
import {
  linkTrainingPeaksCalendarActivities,
  type TrainingPeaksLinkActivity,
} from './trainingpeaks-activity-links'
import {
  parseTrainingPeaksCalendar,
  type TrainingPeaksCalendar,
  type TrainingPeaksCalendarActivityLink,
  type TrainingPeaksCalendarPeak,
  type TrainingPeaksCalendarWorkout,
} from './trainingpeaks-calendar'

// Real-cache verification cannot manufacture duplicate candidates, conflicting
// source IDs, stale links, or mixed provider evidence. These boundary cases must
// leave gaps rather than send a workout to an unrelated activity page.
function workout(
  overrides: Partial<TrainingPeaksCalendarWorkout> = {},
): TrainingPeaksCalendarWorkout {
  return {
    id: '42',
    source: 'trainingpeaks',
    date: '2026-10-05',
    title: 'Evening run',
    sport: 'run',
    workoutTypeId: 3,
    description: '',
    planned: { durationSeconds: 3600, distanceMeters: 10000, tss: 60 },
    actual: { durationSeconds: 2700, distanceMeters: 8000, tss: 47.5 },
    status: 'completed',
    startTime: '20:00:42',
    startTimePlanned: null,
    order: null,
    ...overrides,
  }
}

function activity(overrides: Partial<TrainingPeaksLinkActivity> = {}): TrainingPeaksLinkActivity {
  return {
    id: '123',
    name: 'The existing activity title',
    sport: 'run',
    startDate: '2026-10-06T00:00:42Z',
    startDateLocal: '2026-10-05T20:00:42Z',
    distance: 8000,
    movingTime: 2700,
    elapsedTime: 3000,
    ...overrides,
  }
}

function calendar(workouts: TrainingPeaksCalendarWorkout[]): TrainingPeaksCalendar {
  return {
    version: 1,
    source: 'trainingpeaks',
    fetchedAt: '2026-10-06T12:00:00.000Z',
    coverage: [{ since: '2026-10-01', until: '2026-10-31', fetchedAt: '2026-10-06T12:00:00.000Z' }],
    workouts,
  }
}

test('links by the recorded local date and keeps native TrainingPeaks measurements untouched', () => {
  const input = calendar([workout()])
  const snapshot = structuredClone(input)
  const linked = linkTrainingPeaksCalendarActivities(input, [activity()])
  assert.deepEqual(linked.workouts[0].activity, {
    id: '123',
    date: '2026-10-05',
    title: 'The existing activity title',
    match: 'recording',
  })
  assert.deepEqual(linked.workouts[0].actual, snapshot.workouts[0].actual)
  assert.deepEqual(linked.workouts[0].planned, snapshot.workouts[0].planned)
  assert.deepEqual(input, snapshot)
})

test('linked recording peaks survive the public calendar parser with source provenance', () => {
  const peaks: TrainingPeaksCalendarPeak[] = [
    { seconds: 5, heartRateBpm: 170, heartRateSource: 'garmin', powerWatts: 500 },
    { seconds: 60, heartRateBpm: null, heartRateSource: null, powerWatts: 0 },
  ]
  const linked = linkTrainingPeaksCalendarActivities(calendar([workout()]), [activity({ peaks })])
  const parsed = parseTrainingPeaksCalendar(JSON.parse(JSON.stringify(linked)))
  assert.deepEqual(parsed?.workouts[0].activity?.peaks, peaks)
  assert.deepEqual(parsed?.workouts[0].actual, workout().actual)
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([workout()]), [
      activity({ id: '124', peaks }),
      activity(),
    ]).workouts[0].activity,
    undefined,
  )
  for (const invalid of [
    [{ ...peaks[0], seconds: 59 }],
    [{ ...peaks[0], heartRateBpm: 0 }],
    [{ ...peaks[0], heartRateSource: null }],
    [{ ...peaks[0], powerWatts: -1 }],
    [peaks[0], peaks[0]],
  ]) {
    const corrupted = structuredClone(linked)
    assert.ok(corrupted.workouts[0].activity)
    Object.assign(corrupted.workouts[0].activity, { peaks: invalid })
    assert.equal(parseTrainingPeaksCalendar(corrupted), null)
  }
})

test('rejects title-only matches, conflicting recordings, and activities outside the supplied emitted set', () => {
  for (const candidate of [
    activity({ startDateLocal: '2026-10-04T20:00:42Z' }),
    activity({ sport: 'bike' }),
    activity({ startDateLocal: '2026-10-05T08:00:42Z' }),
    activity({ movingTime: 7200, elapsedTime: 7200 }),
    activity({ distance: 20000 }),
    activity({ id: '-1' }),
  ])
    assert.equal(
      linkTrainingPeaksCalendarActivities(calendar([workout()]), [candidate]).workouts[0].activity,
      undefined,
    )
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([workout()]), []).workouts[0].activity,
    undefined,
  )
})

test('requires unique one-to-one recording evidence across all workouts and activities', () => {
  const sameRecording = calendar([workout(), workout({ id: '43', title: 'A duplicate import' })])
  assert.ok(
    linkTrainingPeaksCalendarActivities(sameRecording, [activity()]).workouts.every(
      item => !item.activity,
    ),
  )
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([workout()]), [
      activity(),
      activity({ id: '124' }),
    ]).workouts[0].activity,
    undefined,
  )
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([workout()]), [activity(), activity()]).workouts[0]
      .activity,
    undefined,
  )
  const commutes = calendar([
    workout({ sport: 'bike', workoutTypeId: 2, startTime: '08:00:00' }),
    workout({ id: '43', sport: 'bike', workoutTypeId: 2, startTime: '17:00:00' }),
  ])
  const recordings = [
    activity({ id: '123', sport: 'bike', startDateLocal: '2026-10-05T08:00:00Z' }),
    activity({ id: '124', sport: 'bike', startDateLocal: '2026-10-05T17:00:00Z' }),
  ]
  assert.deepEqual(
    linkTrainingPeaksCalendarActivities(commutes, recordings).workouts.map(
      item => item.activity?.id,
    ),
    ['123', '124'],
  )
  assert.deepEqual(
    linkTrainingPeaksCalendarActivities(commutes, recordings.toReversed()).workouts.map(
      item => item.activity?.id,
    ),
    ['123', '124'],
  )
})

test('uses explicit Strava IDs with date, sport, and recording conflict checks', () => {
  const referenced = workout({ description: 'Strava: https://www.strava.com/activities/123' })
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([referenced]), [activity()]).workouts[0].activity
      ?.match,
    'source-id',
  )
  for (const description of [
    'https://www.strava.com/activities/999',
    'https://www.strava.com/activities/123 and https://strava.com/activities/124',
  ])
    assert.equal(
      linkTrainingPeaksCalendarActivities(calendar([workout({ description })]), [activity()])
        .workouts[0].activity,
      undefined,
    )
  for (const candidate of [
    activity({ sport: 'bike' }),
    activity({ distance: 20000 }),
    activity({ startDateLocal: '2026-10-05T08:00:00Z' }),
  ])
    assert.equal(
      linkTrainingPeaksCalendarActivities(calendar([referenced]), [candidate]).workouts[0].activity,
      undefined,
    )
  assert.equal(
    linkTrainingPeaksCalendarActivities(
      calendar([workout({ description: 'https://strava.com.example.org/activities/123' })]),
      [activity()],
    ).workouts[0].activity?.match,
    'recording',
  )
})

test('allows device timer differences within one verified recording and never mixes provider metrics', () => {
  const strength = workout({
    sport: 'strength',
    workoutTypeId: 9,
    actual: { durationSeconds: 1445, distanceMeters: 0, tss: 12 },
  })
  const recorded = activity({
    sport: 'strength',
    distance: 0,
    movingTime: 1654,
    elapsedTime: 1654,
    garmin: {
      startDate: '2026-10-06T00:00:42Z',
      distanceM: null,
      movingTimeS: 1040,
      elapsedTimeS: 1654,
    },
  })
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([strength]), [recorded]).workouts[0].activity?.id,
    '123',
  )
  const conflicting = activity({
    distance: 5000,
    garmin: {
      startDate: '2026-10-06T00:00:42Z',
      distanceM: 8000,
      movingTimeS: 6000,
      elapsedTimeS: 7200,
    },
  })
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([workout()]), [conflicting]).workouts[0].activity,
    undefined,
  )
  const companion = activity({
    startDate: '2026-10-06T00:01:42Z',
    startDateLocal: '2026-10-05T20:01:42Z',
    distance: 5000,
    garmin: {
      startDate: '2026-10-06T00:00:42Z',
      distanceM: 8000,
      movingTimeS: 2600,
      elapsedTimeS: 3000,
    },
  })
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([workout()]), [companion]).workouts[0].activity
      ?.id,
    '123',
  )
})

test('links a paired Wahoo recording to its canonical virtual ride without mixing provider metrics', () => {
  const completed = workout({
    sport: 'bike',
    workoutTypeId: 2,
    startTime: '18:04:57',
    actual: { durationSeconds: 4857, distanceMeters: 40905.94921875, tss: 126.26 },
  })
  const rouvy = activity({
    sport: 'bike',
    startDate: '2026-10-05T22:04:58Z',
    startDateLocal: '2026-10-05T18:04:58Z',
    distance: 39234.9,
    movingTime: 4803,
    elapsedTime: 4855,
  })
  const wahoo = {
    startDate: '2026-10-05T22:04:57Z',
    distanceM: 40919.35,
    movingTimeS: 4857,
    elapsedTimeS: 4859,
  }
  const input = calendar([completed])
  const snapshot = structuredClone(input)
  assert.equal(linkTrainingPeaksCalendarActivities(input, [rouvy]).workouts[0].activity, undefined)
  const linked = linkTrainingPeaksCalendarActivities(input, [{ ...rouvy, wahoo }])
  assert.equal(linked.workouts[0].activity?.id, rouvy.id)
  assert.equal(linked.workouts[0].activity?.match, 'recording')
  assert.deepEqual(linked.workouts[0].actual, completed.actual)
  assert.deepEqual(input, snapshot)

  for (const invalid of [
    { ...wahoo, startDate: '2026-10-05T20:04:57Z' },
    { ...wahoo, distanceM: 60000 },
    { ...wahoo, movingTimeS: 7000, elapsedTimeS: 7000 },
  ])
    assert.equal(
      linkTrainingPeaksCalendarActivities(input, [{ ...rouvy, wahoo: invalid }]).workouts[0]
        .activity,
      undefined,
    )
  assert.equal(
    linkTrainingPeaksCalendarActivities(input, [
      {
        ...rouvy,
        wahoo: { ...wahoo, distanceM: 39234.9 },
        garmin: { ...wahoo, movingTimeS: 7000, elapsedTimeS: 7000 },
      },
    ]).workouts[0].activity,
    undefined,
  )
  assert.ok(
    linkTrainingPeaksCalendarActivities(calendar([completed, { ...completed, id: '43' }]), [
      { ...rouvy, wahoo },
    ]).workouts.every(item => !item.activity),
  )

  const plannedRouvy = workout({
    id: '4073507140',
    date: '2026-11-27',
    title: 'Over/Under Threshold #1',
    sport: 'bike',
    workoutTypeId: 2,
    description: '15mins warm up\n3 Rounds',
    planned: { durationSeconds: 4800, distanceMeters: null, tss: 74.47 },
    actual: { durationSeconds: 4800, distanceMeters: 29172.970703125, tss: 70.5 },
    startTime: '09:44:08',
  })
  const redundantWahoo = workout({
    id: '4080073517',
    date: '2026-11-27',
    title: 'Indoor Cycling',
    sport: 'bike',
    workoutTypeId: 2,
    description: '',
    planned: { durationSeconds: null, distanceMeters: null, tss: null },
    actual: { durationSeconds: 4830, distanceMeters: 39832.12890625, tss: 79.25 },
    startTime: '09:44:08',
  })
  const virtualRide = activity({
    id: '21144246975',
    name: 'ROUVY - Over/Under Threshold #1 - 2026-11-27',
    sport: 'bike',
    startDate: '2026-11-27T14:44:08Z',
    startDateLocal: '2026-11-27T09:44:08Z',
    distance: 29173,
    movingTime: 4810,
    elapsedTime: 4906,
    wahoo: {
      startDate: '2026-11-27T14:44:08.000Z',
      distanceM: 39832.13,
      movingTimeS: 4830,
      elapsedTimeS: 4911,
    },
  })
  const resolved = linkTrainingPeaksCalendarActivities(calendar([plannedRouvy, redundantWahoo]), [
    virtualRide,
  ])
  assert.deepEqual(
    resolved.workouts.map(item => [item.id, item.activity?.id]),
    [['4073507140', '21144246975']],
  )

  const plannedOnWahoo = { ...plannedRouvy, actual: redundantWahoo.actual }
  const redundantOnRouvy = { ...redundantWahoo, actual: plannedRouvy.actual }
  assert.deepEqual(
    linkTrainingPeaksCalendarActivities(calendar([plannedOnWahoo, redundantOnRouvy]), [
      virtualRide,
    ]).workouts.map(item => [item.id, item.activity?.id]),
    [['4073507140', '21144246975']],
  )

  const unplannedRouvy = {
    ...plannedRouvy,
    description: '',
    planned: { durationSeconds: null, distanceMeters: null, tss: null },
  }
  assert.deepEqual(
    linkTrainingPeaksCalendarActivities(calendar([unplannedRouvy, redundantWahoo]), [
      virtualRide,
    ]).workouts.map(item => [item.id, item.activity?.id]),
    [['4073507140', '21144246975']],
  )

  const annotatedDuplicate = { ...redundantWahoo, description: 'Coach note kept on the Wahoo copy' }
  const ambiguous = linkTrainingPeaksCalendarActivities(
    calendar([plannedRouvy, annotatedDuplicate]),
    [virtualRide],
  )
  assert.equal(ambiguous.workouts.length, 2)
  assert.ok(ambiguous.workouts.every(item => !item.activity))
})

test('matches ancillary sessions without treating zero distance as independent recording evidence', () => {
  const sauna = workout({
    sport: 'other',
    workoutTypeId: 100,
    actual: { durationSeconds: 2700, distanceMeters: 0, tss: 20 },
  })
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([sauna]), [
      activity({ sport: 'sauna', distance: 0 }),
    ]).workouts[0].activity?.id,
    '123',
  )
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([sauna]), [
      activity({ sport: 'run', distance: 0 }),
    ]).workouts[0].activity,
    undefined,
  )
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([{ ...sauna, startTime: null }]), [
      activity({ sport: 'sauna', distance: 0 }),
    ]).workouts[0].activity,
    undefined,
  )
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([workout({ startTime: null })]), [activity()])
      .workouts[0].activity?.id,
    '123',
  )
})

test('clears stale links and never attaches planned workouts', () => {
  const previous: TrainingPeaksCalendarActivityLink = {
    id: '123',
    date: '2026-10-05',
    title: 'Old activity',
    match: 'recording',
  }
  const linked = workout({ activity: previous })
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([linked]), []).workouts[0].activity,
    undefined,
  )
  const planned = workout({
    status: 'planned',
    actual: { durationSeconds: null, distanceMeters: null, tss: null },
    description: 'https://www.strava.com/activities/123',
  })
  assert.equal(
    linkTrainingPeaksCalendarActivities(calendar([planned]), [activity()]).workouts[0].activity,
    undefined,
  )
})

test('validates enriched browser payload links while preserving the cache model', () => {
  const link: TrainingPeaksCalendarActivityLink = {
    id: '123',
    date: '2026-10-05',
    title: 'Existing activity',
    match: 'recording',
  }
  const input = calendar([workout({ activity: link })])
  assert.deepEqual(parseTrainingPeaksCalendar(input), input)
  for (const invalid of [
    { ...link, id: Number.MAX_SAFE_INTEGER + 1 },
    { ...link, id: -1 },
    { ...link, date: '2026-10-06' },
    { ...link, match: 'date-only' },
    { ...link, title: null },
  ])
    assert.equal(
      parseTrainingPeaksCalendar({
        ...input,
        workouts: [{ ...input.workouts[0], activity: invalid }],
      }),
      null,
    )
})
