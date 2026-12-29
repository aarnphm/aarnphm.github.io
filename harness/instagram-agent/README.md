# Instagram chat agent

A bot account for one Instagram group chat. It polls the chat, keeps the whole log in a Durable Object, and answers with Gemini Helium when someone mentions it.

Meta's messaging API does not cover group chats, so this uses the Instagram web client's own requests with the bot account's session. Automation like this is unofficial: Instagram can challenge or ban the account.

## In the chat

| message                             | effect                                                                    |
| ----------------------------------- | ------------------------------------------------------------------------- |
| `@bot catch me up`, or any question | One threaded reply. Replying to the bot also counts as a mention.         |
| `@bot system: <text>`               | Sets the group's prompt, on top of `src/prompt.ts`. Anyone can change it. |
| `@bot system?`                      | Shows the group's prompt and who set it.                                  |
| `@bot reset`                        | Clears the group's prompt.                                                |

## Run it

```sh
insta-agent login <thread-id>         # store the secrets and start
insta-agent status                    # also: pause, resume, users, log [username]
pnpm exec wrangler deploy -c harness/instagram-agent/wrangler.toml   # from the repo root
```

`insta-agent` is `bin/insta-agent`, a link to `agent.sh`. Put it on PATH with `PATH_add harness/instagram-agent/bin` in `.envrc`.

Tab completion is `completions/_insta-agent`. Link it into a folder on `fpath`, such as `/opt/homebrew/share/zsh/site-functions`, and open a new shell.

`login` reads the cookie from the clipboard and writes only to Cloudflare secrets. Run it yourself.

## Behaviour

- It polls every 15 s, or every 60 s after 10 quiet minutes. History loads at 20 messages per poll, up to `BACKFILL_LIMIT`.
- Each answer reads the newest 1,500 to 2,000 messages. The full log stays in SQLite (`users`, `messages`).
- An unsent message is deleted if it was among the messages read in a poll, which is at least the newest 20. Older unsends are not noticed.
- People are called by their full name, or by a nickname once they ask for one ("call me J"). Only the person asking can be renamed, and nobody can take a name in use.
- Gemini reads what people wrote to each other. Messages to the bot and its answers are stored but left out, so a follow-up should reply to the bot's message.
- `@username` in a reply becomes a tag that notifies, if that person is in the chat.
- A deploy reaches the running object within 5 minutes, or at once with `resume`.
- Limits: `DAILY_USD` per day, and 8 answers per person in 10 minutes.
- A login, checkpoint, consent or suspension page halts it. It never retries or solves one. Clear it in a browser as the bot, then run `login` again.
- When Gemini is overloaded it retries the same model 5 times, then says so.

## Verify

```sh
node harness/instagram-agent/e2e/run.mjs                   # real Worker, fake Instagram and Gemini
pnpm exec tsx harness/instagram-agent/e2e/live-gemini.ts   # real Gemini, made-up chat, about $0.09
```

Results go to `docs/verification/instagram-agent/artifacts/`.

`src/instagram.ts` follows request shapes from [mautrix-meta](https://github.com/mautrix/meta), which is AGPL-3.0. Document ids there change when Instagram ships a new web client. If every request starts to fail, compare `DOCS` with `pkg/messagix/graphql/docs.go`.
