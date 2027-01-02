# Instagram chat agent

A bot account for one Instagram group chat. It polls the chat, keeps the whole log in a Durable Object, and answers with Gemini Helium when someone mentions it.

Meta's messaging API does not cover group chats, so this uses the Instagram web client's own requests with the bot account's session. Automation like this is unofficial: Instagram can challenge or ban the account.

## In the chat

| message                                             | effect                                                                                  |
| --------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `@bot catch me up`, or any question                 | One threaded reply. Replying to the bot, or to a message that mentions it, also counts. |
| a message with "bob" in it, or in a thread with him | Counts like a tag.                                                                      |
| `ultrathink` in a question                          | Slower, more careful thinking for that answer.                                          |
| `@bot system: <text>`                               | Sets the group's prompt, on top of `src/answer/prompt.ts`. Anyone can change it.        |
| `@bot system?`                                      | Shows the group's prompt and who set it.                                                |
| `@bot reset`                                        | Clears the group's prompt.                                                              |
| `@bot persona?`, `persona: <name>`                  | Shows the names it answers to. Its owner can set who answers when nobody says a name.   |
| `@bot help?`                                        | Says how to use it. Free, like the next two.                                            |
| `@bot usage?`, `memory?`, `tasks?`                  | Shows the spend, what it remembers, or what is scheduled.                               |

## Run it

```sh
insta-agent login <thread-id>         # store the secrets and start
insta-agent status                    # also: pause, resume, users, log [username], memory, voice
insta-agent ask <username> "question"  # paid preview; does not post a chat reply
insta-agent meter [YYYY-MM-DD]        # aggregate Gemini usage for a Toronto day
insta-agent poll                      # follow what it does, live
insta-agent import <folder>           # older history, from an Instagram export
insta-agent describe <folder>         # its photos, videos and voice messages
insta-agent deploy                    # check, deploy, restart; --fast skips the checks
```

`insta-agent` is `bin/insta-agent`, a link to `agent.sh`. Put it on PATH with `PATH_add harness/instagram-agent/bin` in `.envrc`.

Tab completion is `completions/_insta-agent`. Link it into a folder on `fpath`, such as `/opt/homebrew/share/zsh/site-functions`, and open a new shell.

`login` reads the cookie from the clipboard and writes only to Cloudflare secrets. Run it yourself.

## Personalities

A personality is a name and a description of how it talks. Saying its name calls it, like "irene, what's the plan?". The rest of that thread stays with it until someone says another name. "bob" always calls Bob. A tag without a name goes to the active one, which is Bob unless it was switched.

The description is added to the prompt in `src/answer/prompt.ts` and wins over it on style. Facts, memory and rules stay the same.

```sh
insta-agent persona                       # who it can be, * is active
insta-agent persona push                  # upload every personas/*.md, or: push Irene
insta-agent persona show irene            # what the bot has now
insta-agent persona irene                 # who answers when nobody says a name
insta-agent persona bob                   # back to the default
insta-agent persona remove irene
```

A name that people already use for someone in the chat is refused, because it would answer whenever they talk about that person.

Write each one as Markdown in `personas/`. Git ignores that folder, because this repository is public and a description can be about a real person.

```md
---
name: Irene # without it, the file name
model: gemini-helium # or gemini-4-hydrogen, gemini-4-neon, gemini-4-carbon
thinking: medium # minimal, low, medium, high or xhigh
---

You are the friend who sees everything and says it in five words.
```

All three settings are optional. Neon costs twice as much as Helium, and Carbon 2.7 times. Only Helium has `minimal`, and Carbon has no `xhigh`.

The bot uses its own copy, so push after an edit. A push of the whole folder makes the bot match it: a changed name renames the personality, also when it is the active one, and one without a file is removed. If one file is wrong, nothing changes.

A personality based on someone in the chat borrows their style, says it is a bot, and never speaks for them.

## Watching it

`insta-agent poll` prints each message, thinking step, tool call, answer with its time and cost, reaction and problem as it happens. `--json` prints whole events, for `jq`. `--once` fetches what is new and stops.

Every event is also added to `.cache/events.jsonl`, which git ignores. The next run continues after the last one there. The bot keeps its newest 5,000 events. The file holds chat text, including messages that people unsend later, so delete it when you do not need it.

In the code, `record` and `warn` from `src/events.ts` add an event.

## Measuring prompt changes

Google reuses an earlier request only when a new one continues it, with the model's own reply in it. Two questions that only start the same reuse nothing. So `src/answer/primer.ts` sends the part of the memory that rarely changes (the reference page, the notes about people and a short summary) once, as an exchange that ends in "ready". Every question then continues that exchange, and the shared part costs a twentieth.

- Each prompt has its own primer, so each personality, model and thinking level does too.
- Saved notes, tasks and newer summary lines come with the question, so they count at once.
- A new primer is made when the reference page or a note about someone changes, or after 8 new summary lines.
- Google keeps it for about a minute after the last use. After that a question costs the full price once, and no new primer is needed.
- Without a primer, for "ultrathink" and for scheduled tasks, everything goes in the question.

For an offline check, run `pnpm exec tsx harness/instagram-agent/e2e/prefix-eval.mjs` at the repository root. It compares identical fixtures to the pre-change revision. A longer shared prefix only makes more input eligible for reuse.

For a paid comparison, the last argument of `insta-agent ask <username> "question" [primed|compact|full|control]` selects the view:

- `primed` (default) is what people get.
- `compact` puts the same short summary in the question, without a primer.
- `full` has more summary lines, and `control` has those in the original order.

Repeat the same set of distinct questions per view, alternating which view goes first across runs. Keep the asker, persona, model and thinking fixed. Compare `compact` to `primed` for reuse, then `full` to `compact` for recall. Check voice, corrections to plans, exact quotes and unknown facts blind before comparing mean `usd` per completed preview. Each preview consumes budget, has fewer tools than a live reply, and may upload a formula image for validation.

`meter` groups attempts by purpose, model, thinking, phase and view. The day starts at local midnight. `input` includes `cached`; `tool` is separate. `output` excludes `thought`. Check first-turn `cached / input` across matched groups. Include follow-ups in spend. Media and URL helpers have separate rows and are already included in each preview's total. Unknown attempts lack complete usage or are still pending. The old daily totals include pre-meter work.

The budget holds estimated input and the output allowance for in-flight calls, including a final answer. Learning and exports share the first half of the daily allowance. The guard is approximate: media, search, growing tool results and lost responses can change the bill. The meter counts grounding at gross rates before free quotas.

## Older history

Instagram shows a new member only recent messages. To add the rest, someone who has the whole chat exports it: Accounts Center > Your information and permissions > Export your information, messages only, all time, JSON. Then run `insta-agent import` on the folder of that chat, the one with `message_1.json`. It adds only messages older than what the bot read itself, so running it twice is safe.

`insta-agent describe` takes the same folder. It sends each photo, video and voice message to Gemini once and saves a short note or a transcript with the message, so chat search finds it. It matches messages by their exact time, stops at half of the daily budget, and continues where it stopped when you run it again.

## How it is built

`src/agent.ts` is the Durable Object. On each poll it reads the chat, answers what is waiting, and then lets the memory learn. Everything else belongs to one of four modules or a shared file:

| place            | owns                                                                                            |
| ---------------- | ----------------------------------------------------------------------------------------------- |
| `src/instagram/` | Instagram's requests and data, and the replies still owed to the chat (`outbox.ts`)             |
| `src/chat/`      | The stored messages, people, waiting questions and bot state, `search_chat`, `query_chat`       |
| `src/memory/`    | The summary tree, how the group talks, and notes: per person, reference page, asked for         |
| `src/answer/`    | One answer from question to messages: commands, limits, prompt, links, sources, media, formulas |
| `src/events.ts`  | What happened, for `insta-agent poll`                                                           |
| `src/gemini.ts`  | Every model call. Reserves budget, records attempts and settles observed usage                  |
| `src/tool.ts`    | What a tool is, and how its errors reach the model                                              |

To keep it this size:

- A new tool is one `Tool` object in the module that owns its data, added to the list in `src/answer/think.ts`. Throw `ToolError` for anything the model should read and fix.
- Only `src/gemini.ts` talks to Gemini, and only `src/instagram/` talks to Instagram.
- A new saved value goes in `Meta` in `src/chat/store.ts`. A new table belongs to the class that uses it.
- Before adding a setting, a fallback or a second way to do something, look for one to remove.

## Behaviour

- **Looking things up.** `search_chat` finds messages by their words and catches typos. `query_chat` reads and counts exactly: the model writes a SQLite `SELECT` on a view of the messages. Every query runs in a transaction that is undone, so it cannot change anything. The bot's login is kept in the object's key-value storage, which SQL cannot read. Never put a secret in a table.
- **Live connection** (`src/instagram/live.ts`). Instagram announces each change over a socket, so the bot reads it at once, and another socket shows the typing dots while it works. The connection keeps the object awake, which is billed, so it closes after an hour of silence. A whole month of it is 332,000 of the 400,000 GB-s that the Workers plan includes. `insta-agent status` shows it as `live`.
- As a backup it polls every 60 s. Without the live connection it polls every 15 s, or every 60 s after 10 quiet minutes. History loads at 20 messages per poll, up to `BACKFILL_LIMIT`. Every 5 minutes it reads the last 25 minutes again, so an edited message is updated and an unsent one is deleted. Instagram allows edits for 15 minutes; an unsend after 25 is not noticed.
- **Edited questions** are answered again, as a new reply. An edited `system:`, note or nickname replaces the old one.
- **Reading the chat.** An answer starts from CSV tables: a summary of the whole chat, facts, people, notes, messages per day and the newest 40 messages. The model finds the rest with tools, in up to 10 turns. Its own messages and the ones to it are included, but its answers do not count as evidence, and a catch-up starts from the last thing the asker wrote to the others.
- **Summary tree**, after the one in [UniiChat](https://github.com/VictorTaelin/UniiChat). Every 32 messages become one line, and neighbouring lines are merged in pairs, so each line is written once. The model sees about 40 lines, finer for the newest days, and opens one with `zoom` until it reaches the messages. Messages wait 30 minutes, until they can no longer be edited. Learning stops at half of the daily budget.
- **How the group talks** is one note, rewritten once a day when the chat is quiet and has 80 new messages. It learns style from people only, and from the bot's messages only what people disliked.
- **Reference page.** Once a day the bot rewrites one page of Markdown with lasting facts: how the group works, plans, decisions, running jokes, places and links. Each fact ends with the line of the summary tree it came from, so the bot can open that line to check it. `insta-agent memory --pretty` draws all of the memory, with the tree, and `--pretty 3/12` opens one line of it.
- **Each person** has a short note too, written by the bot from their messages and updated once a day. It changes what the bot brings up with them, and its own voice stays the same. Private matters are left out. Anyone can ask what it has on them, or tell it to forget them. Summaries and this note are told to leave out private matters.
- **Web.** Google search (`WEB_SEARCH`) is followed by a message with up to 3 sources, each as `[page title](address)`, like links in the answer. Google's redirect links and the searches are saved for 90 days and shown by `insta-agent sources`. Its [terms](https://ai.google.dev/gemini-api/terms) ask for the searches to be shown with the answer, and the bot does not do that. Links people posted are read as Markdown: from the site, else with Cloudflare Browser Run (10 hours a month are included), else as a summary by Google, which also handles PDFs. A link in an answer must come from the chat, an opened page or a search.
- **Photos, videos, posts and reels** are described in a separate Gemini call that never sees the chat. Descriptions are saved and searchable. Disappearing photos and stories are never opened. One answer opens at most 6 things.
- **Formulas** are drawn with KaTeX and sent as a photo, because Instagram shows LaTeX as code. If Instagram refuses the photo, plain characters are sent.
- **Its name** is Bob. Each saved personality adds a name, and the name someone says picks who answers. A message with one of those names in it is answered like a tag. So is a reply with words in a thread where he was named or wrote something, up to 30 messages back. He may stay quiet when nobody tagged him and there is nothing to answer, which `poll` shows as `passed`. If a message with a name asks nothing, Gemini also picks one emoji as a reaction. Someone can also have Bob react to all of one person's new messages (`keep_reacting`), for a day and at most 20 an hour.
- **Scheduled tasks** (`src/answer/tasks.ts`). Bob can be asked to do something once, daily, on weekdays, weekly or monthly. At that time the task runs like a question, with only the tools that read, and is posted as a new message. If Gemini cannot write it, the task itself is posted. A missed task runs once, late. Editing the request replaces its task. 20 can wait at a time.
- **`ultrathink`** anywhere in a question sets thinking to `high` for that answer. Bob first sends a short line about the question, so nobody wonders. One step takes about 20 seconds instead of 4, for up to 3 minutes, and other questions wait behind it.
- People are called by their full name, or a nickname they asked for themselves. `@username` in a reply becomes a tag, if that person is in the chat.
- The parts of a long answer are sent 1.5 seconds apart, so that people can read along.
- Limits: `DAILY_USD` per day, and 20 answers per person in 10 minutes. The first question past that gets ⏳ as a reaction, and the rest nothing. A busy Gemini is asked again, always the same model.
- A login, checkpoint, consent or suspension page halts it. It never retries or solves one. Clear it in a browser as the bot, then run `login` again.
- `i.aarnphm.xyz` serves a static 404 page to everyone, which does not start the Worker. A Cloudflare custom rule on the zone, `a-box-of: block /api without a token`, blocks `/api/*` requests that have no `Authorization` header, so those do not start it either. The Worker refuses a wrong token.

## Verify

```sh
node harness/instagram-agent/e2e/run.mjs   # real Worker, fake Instagram and Gemini
insta-agent ask <username> "question"      # the live bot and the real chat, without posting
```

Results go to `docs/verification/instagram-agent/artifacts/`.

`src/instagram/client.ts` follows request shapes from [mautrix-meta](https://github.com/mautrix/meta), which is AGPL-3.0. Document ids there change when Instagram ships a new web client. If every request starts to fail, compare `DOCS` with `pkg/messagix/graphql/docs.go`.
