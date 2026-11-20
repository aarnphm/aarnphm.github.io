import { spawn } from 'child_process'
import { styleText } from 'node:util'
import { GlobalConfiguration } from '../../cfg'
import { QuartzEmitterPlugin } from '../../types/plugin'
import { FullSlug, joinSegments, QUARTZ } from '../../util/path'
import { isSearchExcluded } from '../../util/search-exclude'
import { write } from './helpers'

const DEFAULT_MODEL_ID = 'onnx-community/Qwen3-Embedding-0.6B-ONNX'

const defaults: GlobalConfiguration['semanticSearch'] = {
  enable: true,
  model: DEFAULT_MODEL_ID,
  aot: false,
  dims: 1024,
  dtype: 'fp32',
  shardSizeRows: 1024,
  chunking: { chunkSize: 512, chunkOverlap: 128, noChunking: false },
  vllm: {
    useVllm: false,
    vllmUrl:
      process.env.VLLM_URL || process.env.VLLM_EMBED_URL || 'http://127.0.0.1:8000/v1/embeddings',
    concurrency: parseInt(process.env.VLLM_CONCURRENCY || '8', 10),
    batchSize: parseInt(process.env.VLLM_BATCH_SIZE || '64', 10),
  },
}

function runEmbedBuild(
  jsonlPath: string,
  outDir: string,
  opts: {
    model: string
    dtype: string
    dims: number
    shardSizeRows: number
    chunking: { chunkSize: number; chunkOverlap: number; noChunking: boolean }
    vllm: { useVllm: boolean; vllmUrl?: string; concurrency: number; batchSize: number }
  },
): Promise<void> {
  return new Promise((resolve, reject) => {
    const args = [
      'run',
      joinSegments(QUARTZ, 'embed_build.py'),
      '--jsonl',
      jsonlPath,
      '--model',
      opts.model,
      '--out',
      outDir,
      '--dtype',
      opts.dtype,
      '--dims',
      String(opts.dims),
      '--shard-size',
      String(opts.shardSizeRows),
      '--chunk-size',
      String(opts.chunking.chunkSize),
      '--chunk-overlap',
      String(opts.chunking.chunkOverlap),
    ]

    if (opts.chunking.noChunking) {
      args.push('--no-chunking')
    }

    if (opts.vllm.useVllm) {
      args.push('--use-vllm')
      if (opts.vllm.vllmUrl) {
        args.push('--vllm-url', opts.vllm.vllmUrl)
      }
      args.push('--concurrency', String(opts.vllm.concurrency))
      args.push('--batch-size', String(opts.vllm.batchSize))
    }

    console.log('\nRunning embedding generation:')
    console.log(`  uv ${args.join(' ')}`)

    const proc = spawn('uv', args, { stdio: 'inherit', shell: true })

    proc.on('error', err => {
      reject(new Error(`Failed to spawn uv: ${err.message}`))
    })

    proc.on('close', code => {
      if (code === 0) {
        console.log('Embedding generation completed successfully')
        resolve()
      } else {
        reject(new Error(`embed_build.py exited with code ${code}`))
      }
    })
  })
}

const isoDay = (date: Date | undefined): string | undefined =>
  date && !Number.isNaN(date.getTime())
    ? `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`
    : undefined

/**
 * One date per document for the embeddings store: when the note was written if the
 * frontmatter says so (`date`/`created`/`published`), else its frontmatter `modified`,
 * else the file mtime. `dateSource` lets readers grey out the filesystem guesses.
 */
export function embeddingDate(data: {
  frontmatter?: { created?: unknown; published?: unknown; modified?: unknown }
  dates?: { created: Date; modified: Date; published: Date }
}): { date?: string; dateSource?: 'frontmatter' | 'modified' | 'filesystem' } {
  const fm = data.frontmatter
  const dates = data.dates
  if (!dates) return {}
  const [date, dateSource] =
    fm?.published || fm?.created
      ? [isoDay(dates.published) ?? isoDay(dates.created), 'frontmatter' as const]
      : fm?.modified
        ? [isoDay(dates.modified), 'modified' as const]
        : [isoDay(dates.modified), 'filesystem' as const]
  return date ? { date, dateSource } : {}
}

/** Frontmatter keys that keep a note out of every embeddings store. */
export const EMBEDDING_EXCLUDE_KEYS = ['protected', 'private', 'draft'] as const

export function isEmbeddingExcluded(frontmatter: Record<string, unknown> | undefined): boolean {
  return EMBEDDING_EXCLUDE_KEYS.some(key => Boolean(frontmatter?.[key]))
}

export const SemanticIndex: QuartzEmitterPlugin<
  Partial<GlobalConfiguration['semanticSearch']>
> = opts => {
  const merged = { ...defaults, ...opts }
  const o = {
    enable: merged.enable!,
    model: merged.model!,
    aot: merged.aot!,
    dims: merged.dims!,
    dtype: merged.dtype!,
    shardSizeRows: merged.shardSizeRows!,
    chunking: {
      chunkSize: merged.chunking?.chunkSize ?? defaults.chunking!.chunkSize!,
      chunkOverlap: merged.chunking?.chunkOverlap ?? defaults.chunking!.chunkOverlap!,
      noChunking: merged.chunking?.noChunking ?? defaults.chunking!.noChunking!,
    },
    vllm: {
      useVllm: merged.vllm?.useVllm ?? defaults.vllm!.useVllm!,
      vllmUrl: merged.vllm?.vllmUrl ?? defaults.vllm!.vllmUrl,
      concurrency: merged.vllm?.concurrency ?? defaults.vllm!.concurrency!,
      batchSize: merged.vllm?.batchSize ?? defaults.vllm!.batchSize!,
    },
  }

  return {
    name: 'SemanticIndex',
    getQuartzComponents() {
      return []
    },
    async *partialEmit() {},
    async *emit(ctx, content, _resources) {
      if (!o.enable) return
      if (ctx.argv.watch && ctx.argv.force && o.aot) {
        console.log(
          styleText('yellow', `[emit:Semantic] Skipping embedding text (watch=true, aot=${o.aot})`),
        )
        return
      }

      // Notebooks never reach `content` (NotebookViewer renders them); embed_build.py merges their
      // text from the .ipynb sources, so this JSONL holds Markdown notes only.
      const lines: string[] = []
      for (const [_, file] of content) {
        // `semantic: false`: video transcripts stay out of the embeddings (+35% words otherwise)
        if (file.data.flashcards || file.data.frontmatter?.semantic === false) continue
        // protected pages are encrypted on the site but `text` is their plaintext, and private or
        // draft notes are only filtered when not serving: none of them may reach the embeddings
        // (vectors, passage text, the latent sidecar). embed_build.py and latent/build.py repeat it.
        if (isEmbeddingExcluded(file.data.frontmatter)) continue
        const slug = file.data.slug!
        if (isSearchExcluded(slug)) continue
        const title = file.data.frontmatter?.title ?? slug
        const text = file.data.text
        if (!text) continue
        lines.push(JSON.stringify({ slug, title, text, ...embeddingDate(file.data) }))
      }

      yield write({
        ctx,
        slug: 'embeddings-text' as FullSlug,
        ext: '.jsonl',
        content: lines.join('\n'),
      })

      if (!o.aot) {
        console.log(styleText('blue', `[emit:Semantic] Generating embeddings (aot=${o.aot})...`))

        await runEmbedBuild(
          joinSegments(ctx.argv.output, 'embeddings-text.jsonl'),
          joinSegments(ctx.argv.output, 'embeddings'),
          o,
        )
      } else {
        console.log(
          styleText('yellow', `[emit:Semantic] Skipping embedding generation (aot=${o.aot})`),
        )
      }
    },
    externalResources(_ctx) {
      return {}
    },
  }
}
