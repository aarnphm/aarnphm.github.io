import type { MediaFile } from './answer/opener'
import type { ImportedMessage } from './chat/store'
import type { AgentEnv } from './env'
import { ChatAgent } from './agent'
import { VARIANTS } from './budget'

export { ChatAgent }

function chat(env: AgentEnv) {
  return env.CHAT.getByName('chat')
}

/** Aborting an object rejects the call that asked for it, and the next call gets a new object. */
async function current(env: AgentEnv) {
  await chat(env)
    .restartIfOutdated(env.VERSION.id)
    .catch(error => console.warn('restarted the chat object:', String(error)))
  return chat(env)
}

async function authorized(request: Request, env: AgentEnv) {
  const token = request.headers.get('authorization')?.replace(/^Bearer /, '')
  if (!token || !env.ADMIN_TOKEN) return false
  const digest = (value: string) => crypto.subtle.digest('SHA-256', new TextEncoder().encode(value))
  const [given, expected] = await Promise.all([digest(token), digest(env.ADMIN_TOKEN)])
  const bytes = new Uint8Array(expected)
  return new Uint8Array(given).reduce((diff, byte, i) => diff | (byte ^ bytes[i]!), 0) === 0
}

export default {
  async fetch(request, env) {
    if (!(await authorized(request, env))) return new Response('not found', { status: 404 })
    const url = new URL(request.url)
    const route = `${request.method} ${url.pathname.replace(/^\/api/, '')}`
    if (route === 'GET /status') return Response.json(await chat(env).status())
    if (route === 'GET /meter') {
      const day = url.searchParams.get('day') ?? undefined
      if (day !== undefined && !/^\d{4}-\d{2}-\d{2}$/.test(day))
        return Response.json({ error: 'expected YYYY-MM-DD' }, { status: 400 })
      return Response.json(await chat(env).meter(day))
    }
    if (route === 'GET /log') {
      return Response.json(await chat(env).log(url.searchParams.get('user')))
    }
    if (route === 'GET /events') {
      const after = Number(url.searchParams.get('after')) || 0
      return Response.json(await chat(env).eventsAfter(after))
    }
    if (route === 'GET /users') return Response.json(await chat(env).users())
    if (route === 'GET /personas') return Response.json(await chat(env).personas())
    if (route === 'PUT /personas') {
      const { files, all } = await request.json<{ files: Record<string, string>; all: boolean }>()
      const result = await chat(env).pushPersonas(files, all)
      return Response.json(result, { status: 'error' in result ? 400 : 200 })
    }
    if (route === 'POST /personas' || route === 'DELETE /personas') {
      const { name } = await request.json<{ name: string }>()
      const result = await (request.method === 'POST'
        ? chat(env).usePersona(name)
        : chat(env).removePersona(name))
      return Response.json(result, { status: 'error' in result ? 400 : 200 })
    }
    if (route === 'GET /memory') {
      return Response.json(await chat(env).memories(url.searchParams.has('drawn')))
    }
    if (route === 'GET /sources') return Response.json(await chat(env).sources())
    if (route === 'POST /voice') return Response.json(await chat(env).learnVoice())
    if (route === 'POST /ask') {
      const {
        username,
        request: question,
        variant = 'primed',
      } = await request.json<Record<string, string>>()
      const view = VARIANTS.find(name => name === variant)
      if (!view) return Response.json({ error: 'unknown history view' }, { status: 400 })
      return Response.json(await chat(env).dryRun(String(username), String(question), view))
    }
    if (route === 'POST /import') {
      return Response.json(await chat(env).importHistory(await request.json<ImportedMessage[]>()))
    }
    if (route === 'POST /describe') {
      const { ts, files } = await request.json<{ ts: number; files: MediaFile[] }>()
      return Response.json({ result: await chat(env).describe(ts, files) })
    }
    if (route === 'POST /pause') return Response.json(await chat(env).pause())
    if (route === 'POST /resume') return Response.json(await (await current(env)).resume())
    return new Response('not found', { status: 404 })
  },
  async scheduled(_controller, env) {
    await chat(env).ensureRunning()
  },
} satisfies ExportedHandler<AgentEnv>
