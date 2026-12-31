# Browser capture

## Failure modes to verify

- A carousel inventory can omit slides not visited yet.
- Preloaded recommendations and ads can contribute unrelated image, video, and audio URLs.
- DASH URLs with byte-range parameters return incomplete MP4 fragments.
- The CDN filename extension can differ from the served image format.
- A silent video stream can require a separate audio stream.
- Public and signed-in web views can omit a photo post's music.
- Full-track music URLs can differ from the attached excerpt's start and duration.
- A high-resolution CRF 18 H.264 transcode can be several times larger than Instagram's VP9 stream.
- A browser player can loop; only the downloaded media establishes its actual content and duration.

## Direct Helium capture

The helper uses Node 24+, `/Applications/Helium.app/Contents/MacOS/Helium`, and the newest locally installed `playwright-core` by modification time in the npm `_npx` cache, then the Codex runtime cache. Cache directory hashes change. Do not hard-code one or install a CLI. Use the Nix-provided Node if the shell resolves an older version.

The CLI waits for playable video on reel links. Its JSON records the canonical source, page title, players, image candidates, and observed stream URLs. Keep signed URLs local. This is a discovery inventory, **not** a `process-media.py` manifest. Select the post's media and confirm the posting account before archiving.

For interactive inspection, import the same launcher from the Garden root. It starts listening before navigation and closes its own browser when the callback finishes or throws. Wait for the relevant content inside the callback. For example:

```sh
node --input-type=module - 'POST_URL' <<'JS'
import { withInstagramPost } from './.agents/skills/instagram-download/scripts/helium.mjs'
await withInstagramPost(process.argv[2], async ({ page, source, streams }) => {
  await page.waitForLoadState('load')
  console.log(await page.locator('main').first().ariaSnapshot({ timeout: 10000 }))
  if (source.includes('/reel/')) {
    await page.waitForFunction(() => document.querySelector('video')?.readyState >= 2)
  }
  console.log('Observed streams:', streams.size)
})
JS
```

## Observe the requested media

Use supported read-only DOM inspection to record `currentSrc`, `naturalWidth`, `naturalHeight`, and the player's duration. Scope selection to the requested post. Large image dimensions alone do not distinguish the post from suggested posts.

On a carousel, the owning `ul` contains positioned `li` elements. Their rendered `translateX` positions can establish order when Instagram mounts only the current slide and its neighbors. Save each new slide's file URL and position before navigating. Use the visible Next control and inspect the resulting state. Do not assume the carousel has a fixed length or that every item is an image.

In Helium, record each slide's displayed media before clicking the post's Next button and wait for the displayed slide to change. The `streams` set accumulates across slides. Only when using an extension fallback, consult its `pageAssets` documentation for bundling. If bundling fails, bring the slide back into view and retry its own asset.

For blob-backed video, inspect loaded media assets rather than treating the blob URL as a complete file. The CDN's `efg` query value has sometimes contained base64 JSON with `vencode_tag`, `xpv_asset_id`, `duration_s`, and `bitrate`. Decode it as data, not code. Group renditions by asset identifier, distinguish the `_audio` tag, and match the group to the requested player. Do not select the largest asset from the whole page without that match. If metadata is insufficient, inspect the player's own network requests through the documented browser tools.

Use the public app view first when it exposes the requested media. If a photo's music is missing, inspect the post's own music controls or an already signed-in browser. Treat missing web audio as an access limitation. Never download an unrelated preloaded soundtrack as a substitute.

## Capture schema

Write the captured URLs or bundled file paths into this JSON shape. Positions are positive integers in post order. Each item supplies a `path` or `url`; use `audio_path` or `audio_url` for a video's separate audio. An audio item represents a track attached to a photo or the post as a whole.

```json
{
  "source_url": "https://www.instagram.com/p/SHORTCODE/",
  "account": "account-name",
  "audio_status": "present",
  "items": [
    { "position": 1, "kind": "image", "path": "/absolute/path/downloaded-image.jpg" },
    {
      "position": 2,
      "kind": "video",
      "url": "https://scontent-example.cdninstagram.com/observed-video.mp4?observed_parameters",
      "audio_url": "https://scontent-example.cdninstagram.com/observed-audio.mp4?observed_parameters",
      "expected_duration": 9.87
    }
  ]
}
```

`audio_status` is `present`, `none`, or `not_exposed`. For a photo with an available full music asset, add an audio item with `start_seconds` and `duration_seconds` from the post's own excerpt metadata. Do not infer these values from the track's full duration.

Sources may be local paths or observed HTTPS URLs on Instagram/Meta media CDN hosts. The helper does not authenticate or discover media on its own. It strips only byte-range parameters; preserve the rest of a signed CDN URL.

## Replay

`verification.json` records the exact helper invocation, source paths or CDN host/path, processing commands, outputs, and status. Replay with the original capture manifest while its URLs remain valid, or replace its URL fields with retained local source paths. Browser discovery is refreshed from the actual post each time; never retain another person's browser cookies as a fixture.
