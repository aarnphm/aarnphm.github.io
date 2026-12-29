import assert from 'node:assert/strict'
import test from 'node:test'
import { SITE_ANALYTICS_PATH } from '../quartz/util/site-analytics'
import {
  browserName,
  deviceClass,
  handleSiteAnalyticsRequest,
  osName,
  pagePath,
  readEventPayload,
  siteAnalyticsQueries,
  trafficSource,
  type SiteAnalyticsEnv,
} from './site-analytics'

const CHROME_MAC =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
const SAFARI_IOS =
  'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1'

function fakeEnv() {
  const points: AnalyticsEngineDataPoint[] = []
  const kv = new Map<string, string>()
  const env = {
    SITE_ANALYTICS: {
      writeDataPoint: (point?: AnalyticsEngineDataPoint) => point && points.push(point),
    },
    OAUTH_KV: {
      get: async (key: string) => kv.get(key) ?? null,
      put: async (key: string, value: string) => void kv.set(key, value),
    },
  } as unknown as SiteAnalyticsEnv
  return { env, points, kv }
}

const post = (body: unknown, headers: Record<string, string> = {}) =>
  new Request(`https://aarnphm.xyz${SITE_ANALYTICS_PATH}`, {
    method: 'POST',
    body: JSON.stringify(body),
    headers: {
      'Content-Type': 'text/plain;charset=UTF-8',
      'User-Agent': CHROME_MAC,
      'CF-Connecting-IP': '203.0.113.7',
      Origin: 'https://aarnphm.xyz',
      ...headers,
    },
  })

const send = (env: SiteAnalyticsEnv, request: Request) =>
  handleSiteAnalyticsRequest(request, new URL(request.url), env)

test('payloads must name a known event on a site host', () => {
  assert.equal(readEventPayload({ n: 'pageview', u: 'https://evil.example/x' }), null)
  assert.equal(readEventPayload({ n: 'signup', u: 'https://aarnphm.xyz/' }), null)
  assert.equal(readEventPayload({ n: 'outbound', u: 'https://aarnphm.xyz/' }), null)
  assert.equal(
    readEventPayload({ n: 'outbound', u: 'https://aarnphm.xyz/', t: 'javascript:alert(1)' }),
    null,
  )
  assert.equal(readEventPayload({ n: '404', u: 'https://aarnphm.xyz/', t: 'nope' }), null)
  const outbound = readEventPayload({
    n: 'outbound',
    u: 'https://notes.aarnphm.xyz/thoughts',
    t: 'https://arxiv.org/abs/2401.00001?utm=x#frag',
    w: 1280,
  })
  assert.equal(outbound?.target, 'https://arxiv.org/abs/2401.00001')
  assert.equal(outbound?.width, 1280)
})

test('classifies devices, browsers and systems', () => {
  assert.equal(deviceClass(390), 'Mobile')
  assert.equal(deviceClass(820), 'Tablet')
  assert.equal(deviceClass(1280), 'Laptop')
  assert.equal(deviceClass(1920), 'Desktop')
  assert.equal(deviceClass(null), 'Unknown')
  assert.equal(browserName(CHROME_MAC), 'Chrome')
  assert.equal(browserName(SAFARI_IOS), 'Safari')
  assert.equal(browserName(`${CHROME_MAC} Edg/131.0.0.0`), 'Edge')
  assert.equal(
    browserName('Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0'),
    'Firefox',
  )
  assert.equal(osName(CHROME_MAC), 'macOS')
  assert.equal(osName(SAFARI_IOS), 'iOS')
})

test('sources prefer utm tags, drop internal referrers and www', () => {
  const page = new URL('https://aarnphm.xyz/thoughts/love?utm_source=Newsletter')
  assert.equal(trafficSource(page, 'https://news.ycombinator.com/'), 'newsletter')
  const plain = new URL('https://aarnphm.xyz/thoughts/love')
  assert.equal(trafficSource(plain, 'https://www.google.com/'), 'google.com')
  assert.equal(trafficSource(plain, 'https://notes.aarnphm.xyz/'), '')
  assert.equal(trafficSource(plain, null), '')
  assert.equal(pagePath(new URL('https://aarnphm.xyz/thoughts/')), '/thoughts')
  assert.equal(pagePath(new URL('https://aarnphm.xyz/')), '/')
})

test('records a page view with a stable cookieless visitor hash', async () => {
  const { env, points, kv } = fakeEnv()
  const body = { n: 'pageview', u: 'https://aarnphm.xyz/thoughts/?ref=lobsters', r: null, w: 390 }
  assert.equal((await send(env, post(body)))?.status, 202)
  assert.equal((await send(env, post(body)))?.status, 202)
  assert.equal(points.length, 2)
  const [event, host, path, source, country, device, browser, os, visitor, target] = points[0]
    .blobs as string[]
  assert.deepEqual(
    [event, host, path, source, country, device, browser, os, target],
    ['pageview', 'aarnphm.xyz', '/thoughts', 'lobsters', 'XX', 'Mobile', 'Chrome', 'macOS', ''],
  )
  assert.match(visitor, /^[0-9a-f]{16}$/)
  assert.equal(points[1].blobs?.[8], visitor)
  assert.deepEqual(points[0].indexes, ['aarnphm.xyz'])
  assert.equal(kv.size, 1)
  assert.ok(!visitor.includes('203'))

  await send(env, post(body, { 'CF-Connecting-IP': '198.51.100.9' }))
  assert.notEqual(points[2].blobs?.[8], visitor)
})

test('drops bots, foreign origins and malformed bodies without erroring', async () => {
  const { env, points } = fakeEnv()
  const body = { n: 'pageview', u: 'https://aarnphm.xyz/' }
  for (const request of [
    post(body, { 'User-Agent': 'Mozilla/5.0 (compatible; Googlebot/2.1)' }),
    post(body, { 'User-Agent': `${CHROME_MAC} HeadlessChrome/131.0.0.0` }),
    post(body, { Origin: 'https://evil.example' }),
    post('not json'),
  ]) {
    assert.equal((await send(env, request))?.status, 202)
  }
  assert.equal(points.length, 0)
  const get = new Request(`https://aarnphm.xyz${SITE_ANALYTICS_PATH}`)
  assert.equal((await send(env, get))?.status, 405)
})

test('stats need configuration and the read key', async () => {
  const stats = (env: Partial<SiteAnalyticsEnv>, headers: Record<string, string> = {}) =>
    send(env as SiteAnalyticsEnv, new Request('https://aarnphm.xyz/api/stats', { headers }))
  assert.equal((await stats({}))?.status, 503)
  const configured = {
    ANALYTICS_READ_KEY: 'k3y',
    ANALYTICS_ACCOUNT_ID: 'acct',
    ANALYTICS_API_TOKEN: 'token',
  }
  assert.equal((await stats(configured))?.status, 401)
  assert.equal((await stats(configured, { Authorization: 'Bearer wrong' }))?.status, 401)
})

test('stats SQL takes the host only from the allowlist', () => {
  const scoped = siteAnalyticsQueries('7d', 'notes.aarnphm.xyz')
  assert.match(scoped.totals, /index1 = 'notes\.aarnphm\.xyz'/)
  assert.match(scoped.series, /INTERVAL '1' DAY/)
  assert.match(scoped.outbound, /blob1 = 'outbound'/)
  assert.match(siteAnalyticsQueries('24h', null).series, /INTERVAL '1' HOUR/)
  assert.doesNotMatch(siteAnalyticsQueries('30d', null).pages, /index1/)
})

test('the dashboard page carries a nonce CSP and no inline handlers', async () => {
  const { env } = fakeEnv()
  const response = await send(env, new Request('https://aarnphm.xyz/stats'))
  assert.equal(response?.status, 200)
  const csp = response?.headers.get('Content-Security-Policy') ?? ''
  const nonce = csp.match(/'nonce-([0-9a-f]+)'/)?.[1]
  assert.ok(nonce)
  const html = (await response?.text()) ?? ''
  assert.ok(html.includes(`<script nonce="${nonce}">`))
  assert.doesNotMatch(html, /\son[a-z]+=/)
  assert.equal(response?.headers.get('X-Robots-Tag'), 'noindex, nofollow')
})
