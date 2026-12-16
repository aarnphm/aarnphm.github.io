import { fromHtml } from 'hast-util-from-html'
import { toString } from 'hast-util-to-string'
import { createHash } from 'node:crypto'
import fs from 'node:fs/promises'
import { join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { visit } from 'unist-util-visit'
import {
  DEFAULT_GARMIN_CONNECT_BASE,
  garminConnectRequestHeaders,
  type GarminConnectSession,
} from '../../util/garmin-session'
import { isRecord, type UnknownRecord } from '../../util/type-guards'
import { GarminImportRejected } from '../garmin-fit-upload'
import { resumeAccepted } from './attempts'

const partnerService = DEFAULT_GARMIN_CONNECT_BASE + '/partner-service/'
const activities = 'ACTIVITY_EXPORT'
const marker = 'restore-activities'
interface Sharing {
  key: string
  account: string
  permissions: string[]
}

async function partnerList(session: GarminConnectSession, path: string): Promise<UnknownRecord[]> {
  const response = await fetch(partnerService + path, {
    headers: garminConnectRequestHeaders(session),
    redirect: 'error',
    cache: 'no-store',
    signal: AbortSignal.timeout(15000),
  })
  if (!response.ok) throw new Error(`Garmin partner read failed: HTTP ${response.status}`)
  const data: unknown = await response.json()
  if (!Array.isArray(data) || !data.every(isRecord))
    throw new Error('Unexpected Garmin partner response')
  return data
}

async function sharing(session: GarminConnectSession): Promise<Sharing> {
  const apps = (await partnerList(session, 'user-partner-connection')).filter(
    a => a.applicationName === 'TrainingPeaks',
  )
  const key = apps[0]?.consumerKey
  const profile = apps[0]?.userProfilePk
  if (
    apps.length !== 1 ||
    typeof key !== 'string' ||
    !key ||
    typeof profile !== 'number' ||
    !Number.isSafeInteger(profile)
  )
    throw new Error('Cannot uniquely identify the Garmin → TrainingPeaks connection')
  const grants = (await partnerList(session, 'consumer/permissions')).filter(
    a => a.consumerKey === key,
  )
  const permissions = grants[0]?.permissions
  if (
    grants.length !== 1 ||
    !Array.isArray(permissions) ||
    !permissions.every(p => typeof p === 'string' && p.length > 0) ||
    new Set(permissions).size !== permissions.length ||
    !permissions.includes('WORKOUT_IMPORT') ||
    !permissions.includes('HEALTH_EXPORT')
  )
    throw new Error('Cannot verify TrainingPeaks workout and health permissions on Garmin')
  const account = createHash('sha256')
    .update(JSON.stringify([profile, key, apps[0].createDate]))
    .digest('hex')
  return { key, account, permissions }
}

// Manage Applications repeats the scopes for mobile and desktop. Require both columns
// to agree, rather than treating a login page or an unknown label as "off".
async function trainingPeaksActivities(): Promise<boolean> {
  const cookie = process.env.TRAININGPEAKS_AUTH_COOKIE?.trim()
  if (!cookie || /[^\x21-\x7e]|;/.test(cookie))
    throw new Error('TrainingPeaks permission check needs TRAININGPEAKS_AUTH_COOKIE')
  const response = await fetch('https://www.trainingpeaks.com/account/manage-applications', {
    headers: { Cookie: 'Production_tpAuth=' + cookie, 'Cache-Control': 'no-cache' },
    redirect: 'error',
    signal: AbortSignal.timeout(15000),
  })
  if (!response.ok)
    throw new Error(`TrainingPeaks permissions unavailable: HTTP ${response.status}`)
  const matches: string[][] = []
  visit(fromHtml(await response.text()), 'element', row => {
    if (row.tagName !== 'tr') return
    const cells = row.children
      .filter(c => c.type === 'element' && c.tagName === 'td')
      .map(c => toString(c).trim())
    const label = cells[0]?.match(/^Garmin\s*Permission:\s*(.+)$/)
    if (!label) return
    if (cells[1] !== label[1] || cells[2] !== 'Remove Permission')
      throw new Error('Inconsistent TrainingPeaks permission labels')
    matches.push(label[1].split('/').map(p => p.trim()))
  })
  const scopes = matches[0]
  if (
    matches.length !== 1 ||
    !scopes.includes('Workouts') ||
    !scopes.includes('Health') ||
    !scopes.every(p => ['Workouts', 'Health', "Women's Health", 'Activities'].includes(p))
  )
    throw new Error('Unrecognized Garmin permissions on TrainingPeaks')
  return scopes.includes('Activities')
}

function otherPermissions(share: Sharing): string[] {
  return share.permissions.filter(p => p !== activities)
}

// Garmin takes the full set. Never send an empty set or use its disconnect endpoint.
async function setActivities(session: GarminConnectSession, current: Sharing, on: boolean) {
  const permissions = otherPermissions(current)
  if (on) permissions.push(activities)
  const response = await fetch(
    partnerService + 'consumer/permissions/' + encodeURIComponent(current.key),
    {
      method: 'PUT',
      redirect: 'error',
      signal: AbortSignal.timeout(15000),
      headers: garminConnectRequestHeaders(session, 'application/json'),
      body: JSON.stringify({ permissions }),
    },
  )
  await response.body?.cancel()
  if (!response.ok) throw new Error(`Garmin sharing update failed: HTTP ${response.status}`)
}

async function verify(
  session: GarminConnectSession,
  initial: Sharing,
  on: boolean,
  waitForPartner = false,
) {
  const current = await sharing(session)
  if (
    current.account !== initial.account ||
    JSON.stringify(otherPermissions(current).sort()) !==
      JSON.stringify(otherPermissions(initial).sort()) ||
    current.permissions.includes(activities) !== on
  )
    throw new Error('Garmin did not confirm expected TrainingPeaks permissions')
  // TrainingPeaks applies Garmin's change asynchronously. Only wait after our own PUT.
  for (let attempt = 0; ; attempt++) {
    if ((await trainingPeaksActivities()) === on) return
    if (!waitForPartner || attempt === 4)
      throw new Error('TrainingPeaks did not confirm Garmin Activities change')
    await delay(1000)
  }
}

export async function recoverSharing(session: GarminConnectSession, dir: string) {
  const path = join(dir, marker)
  const owner = await fs.readFile(path, 'utf8').catch(error => {
    if (isRecord(error) && error.code === 'ENOENT') return null
    throw error
  })
  // The provider can still finish a queued upload after a local timeout. Never
  // re-enable forwarding for an accepted job until Garmin gives a terminal result.
  try {
    await resumeAccepted(session, dir)
  } catch (error) {
    if (!(error instanceof GarminImportRejected)) {
      if (owner === null) throw error
      throw new Error(
        'Garmin import still unresolved; Activities left paused. Run pnpm garmin:backfill-cycling --recover to finish the job and restore sharing.',
        { cause: error },
      )
    }
    console.warn('[cycling] Garmin rejected the previously accepted import')
  }
  if (owner === null) return
  for (let attempt = 0; ; attempt++) {
    try {
      const current = await sharing(session)
      if (current.account !== owner)
        throw new Error('Garmin connection changed; check TrainingPeaks Activities manually')
      // Preserve other settings even if someone changed them during the upload.
      if (!current.permissions.includes(activities)) await setActivities(session, current, true)
      await verify(session, current, true, true)
      await fs.unlink(path)
      return
    } catch (error) {
      if (attempt === 2)
        throw new Error(
          'Verify Garmin → TrainingPeaks Activities now: automatic restore not confirmed',
          { cause: error },
        )
      await delay(1000)
    }
  }
}

export async function withActivitiesPaused(
  session: GarminConnectSession,
  dir: string,
  run: (check: () => Promise<void>) => Promise<void>,
) {
  const initial = await sharing(session)
  const on = initial.permissions.includes(activities)
  if ((await trainingPeaksActivities()) !== on)
    throw new Error('Garmin and TrainingPeaks disagree on Activities')
  const check = () => verify(session, initial, false)
  // Persist the obligation before the PUT, including when its response is lost.
  if (on)
    await fs.writeFile(join(dir, marker), initial.account, { flag: 'wx', mode: 0o600, flush: true })
  try {
    if (on) await setActivities(session, initial, false)
    await verify(session, initial, false, on)
    await run(check)
  } finally {
    if (on) await recoverSharing(session, dir)
  }
}
