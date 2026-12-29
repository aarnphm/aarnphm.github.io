export type SiteAnalyticsEnv = {
  SITE_ANALYTICS?: AnalyticsEngineDataset
  /** Daily history: the Plausible import and the nightly rollup. Bound by `pnpm analytics:history`. */
  SITE_ANALYTICS_HISTORY?: D1Database
  ASSETS: Fetcher
  OAUTH_KV: KVNamespace
  /** Account that owns the dataset; the SQL API is per account. */
  ANALYTICS_ACCOUNT_ID?: string
  /** Cloudflare API token with Account Analytics: Read. */
  ANALYTICS_API_TOKEN?: string
  /** Shared key the /stats page sends as a bearer token. */
  ANALYTICS_READ_KEY?: string
}
