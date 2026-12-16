import assert from 'node:assert/strict'
import test from 'node:test'
import {
  fitImportActivityId,
  fitImportPollDelay,
  fitImportPollLocation,
  uploadGarminFit,
} from './garmin-fit-upload'

test('accepts only one successful Garmin internal activity ID', () => {
  assert.equal(
    fitImportActivityId({
      detailedImportResult: { successes: [{ internalId: 123 }], failures: [] },
    }),
    '123',
  )
  assert.equal(
    fitImportActivityId({
      data: { detailedImportResult: { successes: [{ internalId: 456 }], failures: [] } },
    }),
    '456',
  )
  assert.throws(
    () =>
      fitImportActivityId({
        detailedImportResult: { successes: [{ externalId: 123 }], failures: [] },
      }),
    /internalId/,
  )
  assert.throws(
    () =>
      fitImportActivityId({
        detailedImportResult: { successes: [{ internalId: 123 }], failures: [{ internalId: 456 }] },
      }),
    /reported a failure/,
  )
  assert.throws(
    () =>
      fitImportActivityId({
        detailedImportResult: {
          successes: [{ internalId: 123 }, { internalId: 456 }],
          failures: [],
        },
      }),
    /exactly one success/,
  )
})

test('keeps FIT import polling on Garmin with bounded delays', () => {
  const request = 'https://connectapi.garmin.com/upload-service/upload'
  assert.equal(
    fitImportPollLocation(request, '/upload-service/status/123'),
    'https://connectapi.garmin.com/upload-service/status/123',
  )
  assert.equal(
    fitImportPollLocation(
      request,
      'https://connectapi.garmin.com/activity-service/activity/status/123/opaque',
    ),
    'https://connectapi.garmin.com/activity-service/activity/status/123/opaque',
  )
  assert.throws(
    () => fitImportPollLocation(request, 'https://connect.garmin.com/gc-api/status/123'),
    /unsafe poll location/,
  )
  assert.throws(() => fitImportPollLocation(request, null), /omitted Location/)
  assert.equal(fitImportPollDelay(null), 1000)
  assert.equal(fitImportPollDelay('2500'), 2500)
  assert.equal(fitImportPollDelay('60000'), 10000)
  assert.equal(fitImportPollDelay('invalid'), 1000)
})

test('a lost status response after Garmin accepted a file resumes the original job', async t => {
  // A failure before acceptance, an interrupted status GET and a rejected import have
  // different outcomes. Only GET can be retried without risking a second upload.
  let accepted = 0
  let interrupted = false
  t.mock.method(globalThis, 'fetch', async (url: string, init?: RequestInit) => {
    if (init?.method === 'POST') {
      accepted++
      return new Response(null, {
        status: 202,
        headers: { Location: '/upload-service/status/123', 'Location-In-Milliseconds': '1' },
      })
    }
    if (url !== 'https://connectapi.garmin.com/upload-service/status/123')
      throw new Error('unknown job')
    if (!interrupted) {
      interrupted = true
      throw new TypeError('connection reset')
    }
    return Response.json({
      detailedImportResult: { successes: [{ internalId: 456 }], failures: [] },
    })
  })
  const id = await uploadGarminFit(
    { headers: {} },
    'https://connectapi.garmin.com',
    'ride.fit',
    new Uint8Array([1]),
  )
  assert.equal(id, '456')
  assert.equal(accepted, 1)
})
