import { TRAINING_CALENDAR_SESSION_API } from '../../../util/training-calendar-access'
import { isRecord } from '../../../util/type-guards'

/** Views that hold calendar data post and hear `locked` and `unlocked` here, across tabs. */
export const TRAINING_CALENDAR_CHANNEL = 'training-calendar-session'

export type TrainingCalendarSession =
  | { ok: true; expiresAt: number }
  /** `message` is an i18n key; empty when a session check finds no session. */
  | { ok: false; message: string }

/**
 * Without a password, checks the session cookie; with one, opens a session. Throws on a network
 * failure or an invalid session payload.
 */
export const requestTrainingCalendarSession = async (
  password: string | undefined,
  signal: AbortSignal,
): Promise<TrainingCalendarSession> => {
  const response = await fetch(TRAINING_CALENDAR_SESSION_API, {
    method: password === undefined ? 'GET' : 'POST',
    ...(password === undefined
      ? {}
      : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ password }) }),
    signal,
    credentials: 'same-origin',
    cache: 'no-store',
  })
  if (!response.ok)
    return {
      ok: false,
      message:
        response.status === 401
          ? password === undefined
            ? ''
            : 'Incorrect password.'
          : response.status === 429
            ? 'Too many attempts. Try again in 15 minutes.'
            : 'Calendar access is unavailable. Try again later.',
    }
  const session: unknown = await response.json()
  if (
    !isRecord(session) ||
    typeof session.expiresAt !== 'number' ||
    session.expiresAt <= Date.now()
  )
    throw new Error('Invalid calendar session')
  return { ok: true, expiresAt: session.expiresAt }
}
