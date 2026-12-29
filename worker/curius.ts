import { loadCuriusFeedLinks } from './arena-reader-catalogue'
import { handleCuriusPreview, type CuriusPreviewEnv } from './curius-preview'
import {
  fetchCuriusArchive,
  fetchCuriusFollowing,
  fetchCuriusPage,
  fetchCuriusSearch,
  fetchCuriusTrail,
  fetchCuriusTrails,
  fetchCuriusUser,
} from './curius-provider'

export default async function handleCurius(
  request: Request,
  env: CuriusPreviewEnv = {},
): Promise<Response> {
  if (request.method !== 'GET')
    return Response.json({ error: 'Method not allowed' }, { status: 405 })

  const params = new URL(request.url).searchParams
  const query = params.get('query')
  if (query === 'preview' || query === 'preview-image') return handleCuriusPreview(request, env)
  const page = Number(params.get('page') || 0)
  if (!Number.isSafeInteger(page) || page < 0)
    return Response.json({ error: 'Invalid Curius page' }, { status: 400 })

  try {
    switch (query) {
      case 'user':
        return Response.json({ user: await fetchCuriusUser() })
      case 'links':
        return Response.json(await fetchCuriusPage(page))
      case 'searchLinks':
        return Response.json({ links: await fetchCuriusSearch() })
      case 'archive': {
        const links = env.ARENA_CONTENT
          ? await loadCuriusFeedLinks(env.ARENA_CONTENT, true)
          : await fetchCuriusArchive()
        return Response.json({ links })
      }
      case 'following':
        return Response.json({ following: await fetchCuriusFollowing() })
      case 'trails': {
        const hash = params.get('name')
        return Response.json(
          hash ? await fetchCuriusTrail(hash, page) : { trails: await fetchCuriusTrails() },
        )
      }
      default: {
        const [user, { links }, following, trails] = await Promise.all([
          fetchCuriusUser(),
          fetchCuriusPage(0),
          fetchCuriusFollowing(),
          fetchCuriusTrails(),
        ])
        return Response.json({ user, links, following, trails })
      }
    }
  } catch {
    return Response.json(
      { error: 'Could not load Curius data' },
      { status: 502, headers: { 'Cache-Control': 'no-store' } },
    )
  }
}
