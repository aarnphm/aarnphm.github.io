import assert from 'node:assert/strict'
import test from 'node:test'
import { normalizeKind } from './raw-and-kinds'

test('electric mountain-bike rides qualify for Strava stream acquisition', () => {
  assert.equal(normalizeKind('EMountainBikeRide'), 'bike')
})
