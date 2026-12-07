import assert from 'node:assert/strict'
import test from 'node:test'
import { parseTrackingBlock } from './tracking'

test('parses an explicit power provider and rejects unsupported selectors', () => {
  for (const power of ['wahoo', 'strava', 'garmin'])
    assert.equal(
      parseTrackingBlock(null, `activity: 101\nvirtual: true\npower: ${power}`)?.activity?.power,
      power,
    )
  for (const power of ['', 'rouvy', 'wahoo|strava|garmin'])
    assert.equal(parseTrackingBlock(null, `activity: 101\nvirtual: true\npower: ${power}`), null)
})

test('parses authored run environment and track length in metres', () => {
  assert.deepEqual(
    parseTrackingBlock(null, 'activity: 101\nrunEnvironment: track\ntrackLengthM: 200')?.activity,
    {
      activityId: '101',
      garminActivityId: null,
      runEnvironment: 'track',
      trackLengthM: 200,
      virtual: false,
    },
  )
  assert.equal(
    parseTrackingBlock(null, 'activity: 101\nrunEnvironment: treadmill')?.activity?.runEnvironment,
    'treadmill',
  )
  for (const block of [
    'activity: 101\nrunEnvironment: road',
    'activity: 101\nrunEnvironment: treadmill\ntrackLengthM: 200',
    'activity: 101\nrunEnvironment: track\ntrackLengthM: 0',
  ])
    assert.equal(parseTrackingBlock(null, block), null)
})

test('parses authored computer text with or without a provider attachment', () => {
  for (const attachment of ['', '\ngarmin: 24401552199']) {
    assert.deepEqual(
      parseTrackingBlock(
        null,
        `activity: 20220077128${attachment}\ncomputer:   Wahoo ELEMNT BOLT 3  `,
      )?.activity,
      {
        activityId: '20220077128',
        garminActivityId: attachment ? 24401552199 : null,
        computer: 'Wahoo ELEMNT BOLT 3',
        virtual: false,
      },
    )
  }
  assert.equal(parseTrackingBlock(null, 'activity: 20220077128\ncomputer:   '), null)
  assert.equal(parseTrackingBlock(null, 'computer: Wahoo ELEMNT BOLT 3'), null)
  assert.equal(
    parseTrackingBlock(null, 'activity: 20220077128\ngarmin: 24401552199\ncomputer:   ')?.activity
      ?.computer,
    undefined,
  )
})

test('accepts a linked Wahoo FIT with or without virtual-course tracking', () => {
  for (const suffix of ['', '\nvirtual: true']) {
    const parsed = parseTrackingBlock(
      null,
      `activity: 101\nwahoo: [[triathlon/wahoo/ride.fit|BOLT]]${suffix}`,
    )
    assert.equal(parsed?.activity?.wahooFitPath, 'triathlon/wahoo/ride.fit')
    assert.equal(parsed?.activity?.virtual, suffix.length > 0)
  }
})

test('rejects malformed Wahoo references instead of silently dropping the attachment', () => {
  for (const path of [
    '../ride.fit',
    '/triathlon/wahoo/ride.fit',
    'triathlon/wahoo/../ride.fit',
    'triathlon/wahoo/./ride.fit',
    'triathlon/wahoo/ride.tcx',
    'https://example.com/ride.fit',
    'triathlon/wahoo//ride.fit',
    'triathlon/wahoo/ride.fit#fragment',
  ])
    assert.equal(parseTrackingBlock(null, `activity: 101\nvirtual: true\nwahoo: [[${path}]]`), null)
  assert.equal(parseTrackingBlock(null, 'activity: 101\nvirtual: true\nwahoo: ride.fit'), null)
})

test('parses a virtual Garmin attachment without a tracking date', () => {
  assert.deepEqual(
    parseTrackingBlock(null, 'activity: 20037941355\ngarmin: 24239315396\nvirtual: true'),
    {
      day: null,
      activity: { activityId: '20037941355', garminActivityId: 24239315396, virtual: true },
      fueling: null,
      strength: null,
      moves: null,
      sauna: null,
      trainingExclusion: null,
    },
  )
  assert.deepEqual(
    parseTrackingBlock(null, 'activity: 20037941355\ngarmin: 24239315396')?.activity,
    { activityId: '20037941355', garminActivityId: 24239315396, virtual: false },
  )
  assert.equal(
    parseTrackingBlock(null, 'activity: 20037941355\nvirtual: false')?.activity?.virtual,
    false,
  )
  assert.equal(
    parseTrackingBlock(
      null,
      'date: 2026-09-04\nactivity: 20037941355\ngarmin: 24239315396\nvirtual: true',
    )?.day?.date,
    '2026-09-04',
  )
})

test('rejects malformed virtual activity links without inventing a day', () => {
  for (const activity of ['0', '-1', '20037941355.5', '1e3', '01', ''])
    assert.equal(
      parseTrackingBlock(null, `activity: ${activity}\ngarmin: 24239315396\nvirtual: true`),
      null,
    )
  for (const garmin of ['0', '-1', '24239315396.5', '1e3', '9007199254740992'])
    assert.equal(
      parseTrackingBlock(null, `activity: 20037941355\ngarmin: ${garmin}\nvirtual: true`),
      null,
    )
  assert.equal(parseTrackingBlock(null, 'activity: 20037941355\nvirtual: maybe'), null)
  assert.equal(parseTrackingBlock(null, 'activity: 20037941355'), null)
})

test('parses manual fueling against a Strava activity ID', () => {
  assert.deepEqual(
    parseTrackingBlock(
      null,
      ['date: 2026-07-19', 'activity: 19382727312', 'fueling: 140'].join('\n'),
    ),
    {
      day: {
        date: '2026-07-19',
        weightLbs: null,
        weightKg: null,
        windKph: null,
        windDir: null,
        race: false,
        event: null,
      },
      fueling: { date: '2026-07-19', activityId: '19382727312', caloriesConsumed: 140 },
      activity: null,
      strength: null,
      moves: null,
      sauna: null,
      trainingExclusion: null,
    },
  )
})

test('accepts explicit zero fueling and rejects missing IDs or negative values', () => {
  assert.equal(parseTrackingBlock(null, 'date: 2026-07-19\nfueling: 140')?.fueling, null)
  assert.deepEqual(
    parseTrackingBlock(null, 'date: 2026-07-19\nactivity: 19382727312\nfueling: 0')?.fueling,
    { date: '2026-07-19', activityId: '19382727312', caloriesConsumed: 0 },
  )
  assert.equal(
    parseTrackingBlock(null, 'date: 2026-07-19\nactivity: 19382727312\nfueling: -1')?.fueling,
    null,
  )
})

test('parses skipTraining against a Strava activity ID', () => {
  assert.deepEqual(
    parseTrackingBlock(
      null,
      ['date: 2026-07-26', 'activity: 19476629599', 'skipTraining: true'].join('\n'),
    )?.trainingExclusion,
    { date: '2026-07-26', activityId: '19476629599' },
  )
  assert.equal(
    parseTrackingBlock(null, 'date: 2026-07-26\nskipTraining: true')?.trainingExclusion,
    null,
  )
  assert.equal(
    parseTrackingBlock(null, 'date: 2026-07-26\nactivity: 19476629599\nskipTraining: false')
      ?.trainingExclusion,
    null,
  )
})

test('parses repeated strength exercises with aggregate and individual sets', () => {
  const parsed = parseTrackingBlock(
    null,
    [
      'date: 2026-08-06',
      'activity: 19633452010',
      'strengthVolume: 1800.1 lb',
      'strengthSets: 15',
      'strengthReps: 90',
      'exercise: Press Up Position Walk Out | 2 sets / 20 reps',
      'exercise: KB Straight Leg Deadlift | 10 reps @ 50 lb | 10 reps @ 50 lb',
      'exercise: Plank | 1 set / 30s',
    ].join('\n'),
  )

  assert.deepEqual(parsed?.strength, {
    date: '2026-08-06',
    activityId: '19633452010',
    volumeKg: 816.512,
    totalSets: 15,
    totalReps: 90,
    exercises: [
      {
        name: 'Press Up Position Walk Out',
        setCount: 2,
        repetitions: 20,
        durationS: null,
        sets: [],
      },
      {
        name: 'KB Straight Leg Deadlift',
        setCount: 2,
        repetitions: 20,
        durationS: null,
        sets: [
          { repetitions: 10, durationS: null, weightKg: 22.68 },
          { repetitions: 10, durationS: null, weightKg: 22.68 },
        ],
      },
      { name: 'Plank', setCount: 1, repetitions: null, durationS: 30, sets: [] },
    ],
  })
})

test('requires a Strava activity ID before emitting strength metadata', () => {
  assert.equal(
    parseTrackingBlock(
      null,
      ['date: 2026-08-06', 'strengthVolume: 1800.1 lb', 'exercise: Plank | 30s'].join('\n'),
    )?.strength,
    null,
  )
})

test('parses repeated activity moves with exact per-side repetitions', () => {
  const parsed = parseTrackingBlock(
    null,
    [
      'date: 2026-09-08',
      'activity: 20093785889',
      'move: Roll Eagle | 4 reps per side',
      'move: Roll Center | 4 reps',
      'move: Roll Hurdler | 4 reps per side | 4 reps per side',
    ].join('\n'),
  )

  assert.deepEqual(parsed?.moves, {
    date: '2026-09-08',
    activityId: '20093785889',
    moves: [
      { name: 'Roll Eagle', sets: [{ repetitions: 4, perSide: true }] },
      { name: 'Roll Center', sets: [{ repetitions: 4, perSide: false }] },
      {
        name: 'Roll Hurdler',
        sets: [
          { repetitions: 4, perSide: true },
          { repetitions: 4, perSide: true },
        ],
      },
    ],
  })
  assert.equal(
    parseTrackingBlock(null, 'date: 2026-09-08\nactivity: 20093785889\nmove: Roll Eagle')?.moves,
    null,
  )
  assert.equal(parseTrackingBlock(null, 'date: 2026-09-08\nmove: Roll Eagle | 4 reps')?.moves, null)
})

test('parses a manual sauna session without treating its activity kind as a Strava ID', () => {
  const parsed = parseTrackingBlock(
    null,
    [
      'title: Untangle',
      'date: 2026-08-23',
      'time: 18:30',
      'duration: 75 mins',
      'activity: sauna',
      'temperature: 196F',
      'humidity: 11%',
      'cooldown: cold plunge',
      'htl: 7.7',
    ].join('\n'),
  )

  assert.deepEqual(parsed?.sauna, {
    id: '8202608231830',
    stravaActivityId: null,
    garminActivityId: null,
    title: 'Untangle',
    location: null,
    date: '2026-08-23',
    time: '18:30',
    durationS: 4_500,
    temperatureC: 91.111,
    humidityPct: 11,
    cooldown: 'cold plunge',
    heatTrainingLoad: 7.7,
  })
  assert.equal(parsed?.fueling, null)
  assert.equal(parsed?.strength, null)
  assert.equal(parsed?.trainingExclusion, null)
})

test('parses explicit sauna lap phases and rejects invalid phase labels', () => {
  const body = [
    'activity: sauna',
    'date: 2026-09-17',
    'time: 19:30',
    'duration: 75 mins',
    'temperature: 168F',
    'humidity: 11%',
    'cooldown: cold plunge',
    'strava: 20221226052',
  ]
  const parsed = parseTrackingBlock(
    null,
    [...body, 'lap-phases: Hot Sauna | Cold Plunge | hot sauna | break'].join('\n'),
  )
  assert.deepEqual(parsed?.sauna?.lapPhases, ['hot sauna', 'cold plunge', 'hot sauna', 'break'])
  assert.equal(parsed?.sauna?.stravaActivityId, '20221226052')
  assert.equal(parseTrackingBlock(null, body.join('\n'))?.sauna?.lapPhases, undefined)
  for (const phases of ['', 'hot sauna | swimming', 'hot sauna || break']) {
    assert.equal(
      parseTrackingBlock(null, [...body, `lap-phases: ${phases}`].join('\n'))?.sauna,
      null,
    )
  }
})

test('resolves both Othership locations and preserves unknown sauna locations without coordinates', () => {
  const body = [
    'activity: sauna',
    'date: 2026-08-23',
    'time: 18:30',
    'duration: 75 mins',
    'temperature: 85C',
    'humidity: 11%',
    'cooldown: cold plunge',
  ]
  for (const [input, expected] of [
    [
      'Othership Adelaide',
      { name: 'Othership Adelaide', latitude: 43.6460984, longitude: -79.3977406 },
    ],
    [
      '  OTHERSHIP   yorkville  ',
      { name: 'Othership Yorkville', latitude: 43.6694504, longitude: -79.3922208 },
    ],
    ['Local sauna', { name: 'Local sauna', latitude: null, longitude: null }],
    ['Othership', { name: 'Othership', latitude: null, longitude: null }],
    ['', null],
  ]) {
    assert.deepEqual(
      parseTrackingBlock(null, [...body, `location: ${input}`].join('\n'))?.sauna?.location,
      expected,
    )
  }
})

test('allows an omitted heat load and rejects incomplete sauna metadata', () => {
  assert.deepEqual(
    parseTrackingBlock(
      null,
      [
        'date: 2026-08-20',
        'time: 15:30',
        'duration: 65 min',
        'activity: sauna',
        'temperature: 185F',
        'humidity: 11%',
        'cooldown: natural',
      ].join('\n'),
    )?.sauna,
    {
      id: '8202608201530',
      stravaActivityId: null,
      garminActivityId: null,
      title: null,
      location: null,
      date: '2026-08-20',
      time: '15:30',
      durationS: 3_900,
      temperatureC: 85,
      humidityPct: 11,
      cooldown: 'natural',
      heatTrainingLoad: null,
    },
  )
  assert.equal(
    parseTrackingBlock(
      null,
      [
        'date: 2026-08-20',
        'time: 15:30',
        'duration: 65 min',
        'activity: sauna',
        'temperature: 185F',
        'humidity: 101%',
        'cooldown: natural',
      ].join('\n'),
    )?.sauna,
    null,
  )
})

test('parses sauna provider attachments and rejects invalid activity IDs', () => {
  const body = [
    'date: 2026-09-02',
    'time: 17:30',
    'duration: 75 mins',
    'activity: sauna',
    'temperature: 160F',
    'humidity: 11%',
    'cooldown: cold plunge',
    'htl: 7.7',
  ]
  const parsed = parseTrackingBlock(
    null,
    [...body, 'strava: 20012367069', 'garmin: 24229638323'].join('\n'),
  )?.sauna
  assert.equal(parsed?.stravaActivityId, '20012367069')
  assert.equal(parsed?.garminActivityId, 24_229_638_323)
  assert.equal(parseTrackingBlock(null, [...body, 'strava: 20012367069.5'].join('\n'))?.sauna, null)
  assert.equal(parseTrackingBlock(null, [...body, 'garmin: 24229638323.5'].join('\n'))?.sauna, null)
})

test('parses sauna exercises against linked and standalone activity IDs', () => {
  const body = [
    'title: Guided All Round, Reset',
    'date: 2026-09-08',
    'time: 18:00',
    'duration: 75 mins',
    'activity: sauna',
    'temperature: 160F',
    'humidity: 11%',
    'cooldown: cold plunge',
    'htl: 7.6',
    'garmin: 24290193820',
    'exercise: Glute Bridge | 30s | 30s',
    'exercise: Single-Leg Glute Bridge | 40s | 40s | 40s | 40s',
    'exercise: Single-Leg Glute Bridge to Abductor | 40s | 40s | 40s | 40s',
    'exercise: Invalid | unknown',
  ]
  for (const stravaActivityId of [null, '20094989479']) {
    const parsed = parseTrackingBlock(
      null,
      [...body, ...(stravaActivityId == null ? [] : [`strava: ${stravaActivityId}`])].join('\n'),
    )
    assert.ok(parsed?.sauna)
    assert.ok(parsed.strength)
    assert.equal(parsed.strength.activityId, stravaActivityId ?? parsed.sauna.id)
    assert.equal(parsed.strength.date, '2026-09-08')
    assert.equal(parsed.strength.volumeKg, null)
    assert.equal(parsed.strength.totalSets, null)
    assert.equal(parsed.strength.totalReps, null)
    assert.deepEqual(
      parsed.strength.exercises,
      [
        { name: 'Glute Bridge', durations: [30, 30] },
        { name: 'Single-Leg Glute Bridge', durations: [40, 40, 40, 40] },
        { name: 'Single-Leg Glute Bridge to Abductor', durations: [40, 40, 40, 40] },
      ].map(({ name, durations }) => ({
        name,
        setCount: durations.length,
        durationS: durations.reduce((total, seconds) => total + seconds, 0),
        repetitions: null,
        sets: durations.map(durationS => ({ durationS, repetitions: null, weightKg: null })),
      })),
    )
  }
  for (const invalid of ['strava: 1.5', 'garmin: -1', 'duration: 0 mins']) {
    const parsed = parseTrackingBlock(null, [...body, invalid].join('\n'))
    assert.equal(parsed?.sauna, null)
    assert.equal(parsed?.strength, null)
  }
})
