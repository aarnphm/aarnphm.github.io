import { handlePdfSyncRequest, type PdfSyncEnv, PdfSyncRoom } from './pdf-sync'

// Entry for worker/pdf-sync.dev.toml: the sync relay alone, with no remote bindings.
export default {
  fetch(request, env) {
    return (
      handlePdfSyncRequest(request, env) ?? Response.json({ error: 'not found' }, { status: 404 })
    )
  },
} satisfies ExportedHandler<PdfSyncEnv>

export { PdfSyncRoom }
