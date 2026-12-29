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
insta-agent ask <username> "question"  # what it would answer that person, without posting
insta-agent import <folder>           # older history, from an Instagram export
insta-agent deploy                    # check, deploy, restart; --fast skips the checks
```

`insta-agent` is `bin/insta-agent`, a link to `agent.sh`. Put it on PATH with `PATH_add harness/instagram-agent/bin` in `.envrc`.

Tab completion is `completions/_insta-agent`. Link it into a folder on `fpath`, such as `/opt/homebrew/share/zsh/site-functions`, and open a new shell.

`login` reads the cookie from the clipboard and writes only to Cloudflare secrets. Run it yourself.

## Older history

Instagram shows a new member only recent messages. To add the rest, someone who has the whole chat exports it: Accounts Center > Your information and permissions > Export your information, messages only, all time, JSON. Then run `insta-agent import` on the folder of that chat, the one with `message_1.json`. It adds only messages older than what the bot read itself, so running it twice is safe.

## Behaviour

- It polls every 15 s, or every 60 s after 10 quiet minutes. History loads at 20 messages per poll, up to `BACKFILL_LIMIT`.
- Gemini starts with CSV tables of the facts, the people, messages per day and the newest 40 messages. It finds the rest with `search_chat`, `read_chat` and `count_messages` (`src/tools.ts`), in up to 10 turns. `status` shows the lookups behind the last answer.
- It searches the web with Google (`WEB_SEARCH`), and posts the sources as a second message. Google's terms want result links shown as given, so they are long. A link the model made up is cut down to the site name.
- It opens links that people posted, and reads them as Markdown (`src/page.ts`): from the site if it offers that, else through Cloudflare Browser Run (10 hours a month are included), else as a summary by Google's reader, which also handles PDFs. It can search a long page or read it in parts.
- Photos, videos, posts and reels are described in a separate Gemini call that never sees the chat (`src/reader.ts`). Descriptions are saved on the message (`seen`) and searchable. Disappearing photos and stories are never opened, and Instagram's links to old photos expire. One answer opens at most 6 things.
- People never see the Markdown. A link in an answer is sent as `label: url` without tracking tags, and must come from the chat, an opened page or a search.
- In the chat, `system: ...`, `system?` and `reset` manage the group's prompt, `usage?` shows the spend and `memory?` lists its notes.
- Its memory of the chat is a tree of summaries (`src/tree.ts`), after the one in [UniiChat](https://github.com/VictorTaelin/UniiChat). Every 32 messages become one line, and neighbouring lines are merged in pairs, so each line is written once. Every question starts with the whole chat in about 40 lines, finer for the newest days, and the model opens a line with `zoom` until it reaches the messages. The newest 40 messages wait, so something unsent soon after it was posted is never summarized. Lines are written between polls and stop at half of the daily budget.
- Once a day, when the chat is quiet and has at least 80 new messages, it rewrites one note on how the group talks (`src/memory.ts`), which is always in the prompt. People can ask it to remember or forget up to 40 notes of their own. Summaries and notes are told to leave out private matters.
- Instagram does not draw LaTeX. The model draws a formula with `show_formula`: KaTeX makes the HTML in the Worker (`src/formula.ts`), Browser Run takes the picture, and it is sent as a photo after the text. If Instagram refuses the photo, the formula is sent in plain characters.
- Instagram shows Markdown literally, so it is turned into plain text with bullets and bare links.
- An unsent message is deleted if it was among the messages read in a poll, which is at least the newest 20. Older unsends are not noticed.
- People are called by their full name, or by a nickname once they ask for one ("call me J"). Only the person asking can be renamed, and nobody can take a name in use.
- Gemini reads what people wrote to each other. Messages to the bot and its answers are stored but left out, so a follow-up should reply to the bot's message.
- `@username` in a reply becomes a tag that notifies, if that person is in the chat.
- A deploy reaches the running object within 5 minutes, or at once with `resume`.
- `i.aarnphm.xyz` serves a static 404 page (`public/`) to everyone, which does not start the Worker. Only `/api/*` does, and it refuses callers without the admin token before it touches the Durable Object.
- Limits: `DAILY_USD` per day, and 8 answers per person in 10 minutes.
- A login, checkpoint, consent or suspension page halts it. It never retries or solves one. Clear it in a browser as the bot, then run `login` again.
- When Gemini is overloaded it retries the same model 5 times, then says so.

## Verify

```sh
node harness/instagram-agent/e2e/run.mjs                   # real Worker, fake Instagram and Gemini
pnpm exec tsx harness/instagram-agent/e2e/live-gemini.ts   # real Gemini, made-up chat, about $0.18
```

Results go to `docs/verification/instagram-agent/artifacts/`.

`src/instagram.ts` follows request shapes from [mautrix-meta](https://github.com/mautrix/meta), which is AGPL-3.0. Document ids there change when Instagram ships a new web client. If every request starts to fail, compare `DOCS` with `pkg/messagix/graphql/docs.go`.
