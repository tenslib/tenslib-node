# tenslib for Node

Run language models inside your own Node program. There's no server to set up: open a model file and talk to it.

```bash
npm install @goldnode/tenslib
```

```js
import { Model } from "@goldnode/tenslib"   // or: const { Model } = require("@goldnode/tenslib")

const model = await Model.open("Qwen3-0.6B-Q8_0.gguf")              // a GGUF file or a Hugging Face model directory
// or: await Model.pull("Qwen/Qwen3-0.6B-GGUF:Q8_0")                // by its name on the Hugging Face Hub

const reply = await model.chat({ messages: [{ role: "user", content: "Why is the sky blue?" }], max_tokens: 300 })
console.log(reply.content)

for await (const piece of model.chatStream({ messages: "Tell me a short story" })) {   // a string: one user message
  process.stdout.write(piece.text)
}
```

It uses your NVIDIA graphics card if you have one, or the graphics in an Apple silicon Mac, and your processor if not. For NVIDIA you only need the normal driver,
not the CUDA toolkit.

If you've used OpenAI's API you'll recognise it, as requests and replies look the same.

- **Models** come from a GGUF file, a Hugging Face model folder, or straight from Hugging Face by name.
- **Chat** takes the same settings as OpenAI's (`messages`, `max_tokens`, `temperature`, `seed`, `stop`, `tools`, `tool_choice`, `response_format` and so on).
  A reply has `content`, `reasoning`, `tool_calls`, `finish_reason` and `usage`.
- **Replies as they're written:** `chatStream` gives you pieces (`"answer"`, `"reasoning"` or `"tool_call"`). Leave the loop to stop the model. At the
  end, the stream's `reply` has the whole thing.
- **Tools and JSON answers** work with any chat model. With a JSON schema, the model can only write JSON that fits.
- **Pictures,** with a model that can see: `model.chat({ messages: "What's in this?", images: ["cat.jpg"] })`, as PNG or JPEG files or their bytes. Open it with
  `{ projector: true }` to load the part that sees: it's in a Hugging Face folder, or in the `mmproj` file beside a GGUF. You can give that file's path instead.
- **A server for other programs:** `const server = await model.serve({ port: 8080 })` gives them OpenAI's API at `server.url + "/v1"`, and a page to chat on if you open
  `server.url` in a browser. It runs until you call `server.close()`. Only your own computer can reach it unless you say otherwise.
- **Embeddings and reranking,** with models made for them: `model.embed(["text", ...])` gives you `Float32Array`s, and `model.rerank(query, documents)` gives you scores.
- **Downloads** go in the same place as Hugging Face's own tools use, so nothing gets downloaded twice. They carry on if they're cut off, and every file is
  checked. A model you already have opens without going online. `pull(name, { onProgress, signal })` tells you how far it's got, and lets you stop it.
- **Models bigger than your graphics card** run partly on your processor. With an MoE model, the card keeps the experts it's using.
- **Guessing ahead** makes replies faster when they repeat what's in the chat, and needs no setting up. On an NVIDIA card you can also give it a smaller model to guess
  with (`draft`), or use a model's own guesser if its file has one (`mtp: true`).
- **Fast or exact:** fast is the default. `{ mode: "exact" }` gives the same reply on every computer, only slower. `"fp4"` reads prompts in 4 bits, on an RTX 50 series card.
  `{ device: "cpu" }` leaves the graphics card alone.
- **Doesn't hold up your program:** models work on threads of their own, not the ones Node uses for files and the network. Each model does one request
  at a time, and others wait their turn.

## What's in it

| `Model` | |
|---|---|
| `Model.open(path, options)` | options: `device`, `mode`, `context`, `gpuMemoryGb`, `chatTemplate`, `thinking`, `id`, `projector`, `draft`, `draftMax`, `mtp`, `expertStore`, `promptCacheGb` |
| `Model.pull(name, options)`, `pull(name, options)` | open by Hub name (the cache first); download (the Hub's latest). `onProgress` and `signal` with both |
| `chat(request)`, `chatStream(request)` | a `Promise` of the reply; an async iterable of pieces. `images` with both |
| `serve({ host, port, apiKey, chatPage })` | a running `Server`, with `url` and `close()` |
| `embed(input, request)`, `rerank(query, documents, { topN })` | vectors; documents' scores, most relevant first |
| `info` | what the model is: `kind`, `device`, context, warnings |
| `close()` | frees its memory. Do this before opening another model in its place, as JavaScript only tidies up when it feels like it |

If something goes wrong you get a `RequestError` (the model can't do what you asked, with OpenAI's `status`, `type`, `param` and `code`) or a
`TenslibError` (the model can't be opened or run). TypeScript types are included.

It works with Node 18 and later on Linux (x86-64 and ARM), macOS (Apple silicon and Intel) and Windows. npm gets the right version for you.

## What it doesn't do yet

It can't work on several requests at the same time, listen to sound or watch video, or give you log probabilities. If you ask for
something it can't do, it tells you.

## The rest of the project

This is built on [tenslib](https://github.com/tenslib/tenslib), a Rust library, and a spare time project I started to learn how language models work. There's also
[tenslib for Python](https://github.com/tenslib/tenslib-python), and [tensrun](https://github.com/goldnode/tensrun) if you'd like a chat program, or a server with the same API.

## Working on it

`make check` runs everything: formatting, clippy, building the module, checking the types in `tenslib.d.ts`, and the tests. The tests make their own tiny
model with random weights. It talks nonsense, but it shows that everything round it works.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option. The native modules hold compiled Rust crates under their own licences: THIRD-PARTY-LICENSES.txt.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
