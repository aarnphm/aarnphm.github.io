import {
  isSiteAnalyticsHost,
  missingPagePath,
  SITE_ANALYTICS_IGNORE_KEY,
  SITE_ANALYTICS_PATH,
  type SiteAnalyticsEvent,
} from '../../util/site-analytics'

// Page views, 404s and outbound clicks for the worker collector at SITE_ANALYTICS_PATH.
// No cookies or storage: the worker derives a daily visitor hash from IP and user agent.

function ignored(): boolean {
  try {
    return localStorage.getItem(SITE_ANALYTICS_IGNORE_KEY) === '1'
  } catch {
    return false
  }
}

if (
  !window.siteAnalyticsReady &&
  isSiteAnalyticsHost(location.hostname) &&
  !navigator.webdriver &&
  !ignored()
) {
  window.siteAnalyticsReady = true

  // Only the first view of this document carries the external referrer and its utm tags.
  let referrer: string | null = document.referrer || null
  let lastPath: string | null = null

  const send = (n: SiteAnalyticsEvent, t?: string) => {
    const body = JSON.stringify({
      n,
      u: location.href,
      r: n === 'pageview' ? referrer : null,
      w: window.innerWidth,
      ...(t ? { t } : {}),
    })
    if (n === 'pageview') referrer = null
    try {
      if (navigator.sendBeacon?.(SITE_ANALYTICS_PATH, body)) return
    } catch {}
    void fetch(SITE_ANALYTICS_PATH, {
      method: 'POST',
      body,
      keepalive: true,
      credentials: 'omit',
    }).catch(() => {})
  }

  // 'nav' fires once on load and after each SPA navigation; query-only changes (stacked notes) are the same page.
  document.addEventListener('nav', () => {
    if (location.pathname === lastPath) return
    lastPath = location.pathname
    send('pageview')
    if (document.body.dataset.slug === '404') send('404', missingPagePath(location.pathname))
  })

  const onLinkClick = (event: MouseEvent) => {
    if (event.type === 'auxclick' && event.button !== 1) return
    // composedPath reaches links inside shadow roots (the homepage trail).
    const origin = event.composedPath()[0]
    if (!(origin instanceof Element)) return
    const anchor = origin.closest('a[href]')
    if (!(anchor instanceof HTMLAnchorElement)) return
    let url: URL
    try {
      url = new URL(anchor.href, location.href)
    } catch {
      return
    }
    if (url.protocol !== 'http:' && url.protocol !== 'https:') return
    if (url.hostname === location.hostname || isSiteAnalyticsHost(url.hostname)) return
    send('outbound', `${url.origin}${url.pathname}`)
  }

  document.addEventListener('click', onLinkClick, { capture: true, passive: true })
  document.addEventListener('auxclick', onLinkClick, { capture: true, passive: true })
}
