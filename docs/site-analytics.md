# Site analytics

`/stats` shows page views, visitors, sources, 404s and outbound clicks for every host of the site. The worker collects the events itself, without cookies. The Plausible history from January 2024 is part of the same numbers.

## Where the numbers live

| Store                                            | Holds                                                               | Kept for     |
| ------------------------------------------------ | ------------------------------------------------------------------- | ------------ |
| Workers Analytics Engine, `site_analytics`       | one data point per event, from `POST /api/rx`                       | three months |
| D1, `SITE_ANALYTICS_HISTORY`, origin `plausible` | daily counts from the two Plausible exports                         | always       |
| D1, `SITE_ANALYTICS_HISTORY`, origin `rollup`    | daily counts of each finished UTC day, copied from Analytics Engine | always       |

At 00:20 UTC the worker's `scheduled` handler copies the finished days to D1 and stores the last copied day. It reads the last two days again for late events, and catches up after a missed night. `/api/stats` reads D1 through that day and Analytics Engine after it. The last 24 hours come from Analytics Engine alone.

Without the D1 binding the page still works, but only from Analytics Engine.

## Load the Plausible history

Run this once from a terminal that can sign in to Cloudflare, then deploy:

```sh
pnpm analytics:import ~/Downloads/<apex>.zip ~/Downloads/<all-hosts>.zip --since 2026-01-01
```

The command creates the D1 database, adds its binding to `wrangler.toml`, applies the migrations and loads the rows. You can run it again: it replaces the import and leaves the rollup alone. The order of the zips does not matter.

The free Workers plan allows 100,000 D1 row writes a day, for the whole account. The days from 1 January 2026 are 67,224 writes. The older days are 66,646, so load them on another day, with `--before 2026-01-01` in place of `--since`. A second run of the same part first deletes its rows, and the deletes count as writes too.

Do not commit the exports. This repository is public.

## How to read the numbers

- A visitor counts once a day, in both systems, because the visitor hash changes every UTC day. A total over a longer period is the sum of its days.
- The old script sent each event to a Plausible site for `aarnphm.xyz` and to one that counted every host. The import does not add them. "All hosts" is the `aarnphm.xyz` export through 6 November 2025 and the shared export after it.
- `notes.`, `stream.` and `t.` had no Plausible site of their own. Their history has page views and visitors per page, but no total of visitors. The page shows "–" for a total it does not know.
- The import has no bounce rate, visit duration or scroll depth. They are only in the exports.

## Secrets

`/api/stats` needs the wrangler secrets `ANALYTICS_ACCOUNT_ID`, `ANALYTICS_API_TOKEN` (Account Analytics: Read) and `ANALYTICS_READ_KEY`, the key you type into `/stats`. The rollup uses the first two.
