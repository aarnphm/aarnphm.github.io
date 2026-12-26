# Browser capture, classic adapter v1

Use `mcp__cua_repl.js` in the current session. Start with
`let browser = await cua.getBrowser({id: 'chrome'})` and read its returned
documentation. Name the session, then use `let tab = await browser.tabs.new()`
and `await tab.goto(url)`. Track task tab IDs from creation, even if navigation
fails. Keep user tabs and groups untouched. In finally, close only owned tabs
and verify their absence with `cua.listTabs({browser: browser.browserId, emit:false})`.
Use native Helium controls for cleanup if an extension prevents tab attachment;
verify the selected task tab and URL before closing.

### Helium preflight

Tab enumeration alone is insufficient. Read `await tab.playwright.domSnapshot()`.
If Chrome reports an extension UI, inspect Helium with `cua.getApp('Helium')`
and fresh `getAXState` output. Curius can inject an overlay-tooltip frame even
without a visible popup. On this laptop, for the authorized wind backfill and
scheduled syncs only, if that frame blocks attachment:

1. Prepare the blank task tabs first. Use the Curius toolbar menu → Manage
   Extension in a task-owned settings tab. Verify
   extension name and original enabled state. Leave site permissions untouched.
   If already off, do not toggle it. Avoid overlapping other syncs.
2. Temporarily switch only Curius off using the native UI. Load fresh task
   reports in a bounded batch. Wait for the View on Strava links. Previously
   loaded pages can retain the frame. If focus changes, reacquire the settings
   tab by name and verify its identity before interacting.
3. In finally, immediately restore the original switch and verify it by name
   and state, including on failure, **before** graph capture. Keep loaded
   reports open without reloading. Close the owned settings tab. Never leave Curius disabled for a retry.
   If restoration fails, prioritize restoring and alert the user.
4. Confirm the report can still be read. If blocked, report the shared
   failure once. Native screenshots cannot supply runtime or chart arrays.

Open `https://mywindsock.com/activity/<id>/` in the task tab and read its DOM
snapshot. Use classic only. Verify the final origin is https://mywindsock.com
and path is exactly /activity/<id>/. On a Surface redirect use the provider’s
classic view, then reopen the canonical link. If unavailable, keep the batch
pending. Never import Surface data as classic. Wait for populated Moving Time,
Distance and Totals without changing
analysis start time, profile, or weather. Check the visible View on Strava link
and the cached exact string ID/start. On live pages, global `stravaID` is `0`
(serialized as `"0"` in new captures and retained as `0` in historical
checksum-covered captures), `courseID` is a separate positive provider identity,
and `forecast[*].side_of_road` may be `null` on runs.

## Complete graph and runtime capture

Read `quartz/scripts/mywindsock-browser-session.mjs` before using it. Inspect
`await tab.capabilities.list()`, then the returned CDP documentation. Use
the tab-scoped CDP channel for the provider runtime, not read-only Playwright
evaluation. Start only after the analysis is populated. Compare the exact
recording start to the cached Strava start before continuing.

```js
let cdp = await tab.capabilities.get('cdp')
let session =
  await import('file:///Users/aarnphm/workspace/garden/quartz/scripts/mywindsock-browser-session.mjs')
let bundle = await session.startGraphCapture(tab, cdp)
nodeRepl.write([bundle.stravaId, bundle.rideTimestamp, bundle.menu.length])
// Repeat bounded batches until all menu keys are accounted for. Inspect failures.
let results = await session.captureGraphBatch(tab, cdp, bundle, 6)
nodeRepl.write(results.map(({ key, state }) => [key, state]))
await session.captureInlineGraphs(tab, cdp, bundle)
// Only when the canonical file lacks a runtime capture:
nodeRepl.write(await session.exportRuntimeCapture(tab, cdp, bundle))
```

Each batch saves `docs/verification/mywindsock-ingestion/artifacts/checkpoints/<id>.json`.
Runtime export saves `<id>.runtime.json` beside it without printing the payload or relying on browser downloads. Import runtime first, then
use `ingest-mywindsock.ts graphs` for the graph bundle. Existing runtime
captures need only the `graphs` command. After an interruption, load the
checkpoint from disk, verify its ID/course/start against the current page, and
resume batches. Do not call `startGraphCapture` over that partial checkpoint.
Keep batches within the current call timeout; never wait on
background `requestAnimationFrame`, which remains suspended on hidden tabs.

If the menu collapses during initial load, check readiness and retry
`startGraphCapture` before any graph checkpoint. A single selected chart is
not a complete inventory. The observed menu has 33 entries. The two Gradient labels use distinct keys:
`virt_grade` is wind adjusted and `grade` is actual. Capture **every visible
entry**, even an empty distribution. Capture inline weather ranking and wind
rose charts. Preserve all graphsets, native axes, category labels, series and
non-finite JSON pointers. A chart can use elapsed time, distance, duration,
category bins, or polar bearings; leave those coordinates intact.

Delta/Delta Variance require a performance change when their comparison series
are empty. Mark that condition unavailable, retaining the empty native template.
The AI entry can retain the previous chart without generating a pacing result;
never label those stale series as AI data. 3D Perspective supplies an elevation
plot; its route geometry and virtual elevation are in the runtime capture.
Do not generate experiments. On a run, model CdA menu series remain unverified
and do not establish measured cycling CdA.

The long classic menu defeated locator scrolling during earlier captures. The
helper invokes each inspected DOM list item in-page, then checks the selected
key and fresh UI snapshot. If selectors or rendering change, inspect the new
DOM and record a failed section instead of inventing an internal command.

## Adapter exclusions and interpretation limits

The runtime adapter (`quartz/scripts/mywindsock-browser-capture.js`) excludes
`data.hex`, `data.windline_latlng`, `forecast.requested`, and account/profile
names and identifiers, and rejects unsafe numeric `stravaID` or `courseID`
globals before stringification. It captures scoped `dataarea`, `weatherarea`,
and navigator labels without serializing full HTML, cookies, storage, account
globals, request headers, or the surrounding page. The strict importer also
rejects nested authentication fields and unsupported shapes.

Known interpretation limits: analysis time is hours; accumulated distance is
kilometres; ground speed is km/h; `airdist_acc` is Air Penalty, distinct from
total air distance. Live CdA has fewer samples than the shared time array, so
use its chart's own coordinates. Wind bearings, full apparent-air semantics,
profile selection, forecast/historical provenance, and `cda_sd` are unresolved.
Preserve raw values and pending work when those limits affect an interpretation.
