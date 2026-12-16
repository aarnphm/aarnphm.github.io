import fs from 'node:fs/promises'
import { join } from 'node:path'
import type { Recording } from './recordings'
import {
  DEFAULT_GARMIN_CONNECT_BASE as base,
  type GarminConnectSession,
} from '../../util/garmin-session'
import { isRecord } from '../../util/type-guards'
import { GarminImportRejected, pollFitImport, uploadGarminFit } from '../garmin-fit-upload'
import { sameRide, type Ride } from './plan'

const pending = 'accepted-import'
const options = { mode: 0o600, flush: true }

interface Attempt {
  name: string
  wahoo?: string
  strava?: string
  startDate: string
  elapsedTimeS: number | null
}

// Unknown outcomes are never resubmitted, even when the next sync finds a better
// source for the same recording. They must not stall unrelated rides.
export async function unattempted(dir: string, plans: Ride[]) {
  const prior: Attempt[] = []
  for (const name of await fs.readdir(dir)) {
    if (!/^(?:wahoo-\d+\.fit|strava-\d+\.tcx)\.json$/.test(name)) continue
    const row: unknown = JSON.parse(await fs.readFile(join(dir, name), 'utf8'))
    if (
      !isRecord(row) ||
      typeof row.startDate !== 'string' ||
      !Number.isFinite(Date.parse(row.startDate))
    )
      throw new Error(`Invalid Garmin attempt: ${name}`)
    prior.push({
      name,
      wahoo: typeof row.wahoo === 'string' ? row.wahoo : undefined,
      strava: typeof row.strava === 'string' ? row.strava : undefined,
      startDate: row.startDate,
      elapsedTimeS: typeof row.elapsedTimeS === 'number' ? row.elapsedTimeS : null,
    })
  }
  return plans.filter(p => {
    const previous = prior.find(
      a =>
        (p.wahoo && p.wahoo.id === a.wahoo) ||
        (p.strava && p.strava.id === a.strava) ||
        sameRide(p, a),
    )
    if (previous)
      console.warn(
        `[cycling] deferred prior attempt: check ${join(dir, previous.name)} against Garmin`,
      )
    return !previous
  })
}

// One serial upload may be between HTTP 202 and its terminal result. Resume only its
// validated status URL, including after an interruption before permission restoration.
export async function resumeAccepted(session: GarminConnectSession, dir: string) {
  const path = join(dir, pending)
  const url = await fs.readFile(path, 'utf8').catch(error => {
    if (isRecord(error) && error.code === 'ENOENT') return null
    throw error
  })
  if (url === null) return null
  try {
    const id = await pollFitImport(session, base, url, 1000)
    await fs.unlink(path)
    console.log(`[cycling] confirmed accepted import: Garmin ${id}`)
    return id
  } catch (error) {
    if (error instanceof GarminImportRejected) {
      await fs.unlink(path)
      throw error
    }
    throw new Error(
      'Garmin accepted a cycling import but completion is unconfirmed. Check Garmin and TrainingPeaks before retrying.',
      { cause: error },
    )
  }
}

export async function sendRecording(session: GarminConnectSession, dir: string, file: Recording) {
  const attempt = join(dir, file.filename + '.json')
  const source = {
    startDate: file.startDate,
    elapsedTimeS: file.elapsedTimeS,
    wahoo: file.wahoo?.id,
    strava: file.strava?.id,
    sha256: file.sha256,
  }
  await fs.writeFile(attempt, JSON.stringify(source), { ...options, flag: 'wx' })
  const path = join(dir, pending)
  let id: string
  try {
    id = await uploadGarminFit(session, base, file.filename, file.bytes, location =>
      fs.writeFile(path, location, { ...options, flag: 'wx' }),
    )
  } catch (error) {
    if (error instanceof GarminImportRejected) {
      await fs.rm(path, { force: true })
      await fs.writeFile(attempt, JSON.stringify({ ...source, rejected: true }), options)
      throw error
    }
    const confirmed = await resumeAccepted(session, dir)
    if (!confirmed) throw error
    id = confirmed
  }
  await fs.rm(path, { force: true })
  await fs.writeFile(attempt, JSON.stringify({ ...source, garmin: id }), options)
  return id
}
