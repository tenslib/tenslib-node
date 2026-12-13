# tenslib for Node

Language models, run in your own Node process: chat with streaming, tool calls and structured output, embeddings
and reranking, from GGUF files and Hugging Face model directories, on the CPU or an NVIDIA GPU. Requests and replies
take the shape of OpenAI's API, so what you know from it carries over, with no server in between.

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

- **OpenAI's request, in process:** `chat` takes the fields of OpenAI's chat completions by their names (`messages`,
  `max_tokens`, `temperature`, `seed`, `stop`, `tools`, `tool_choice`, `response_format`, ...), as OpenAI's own Node
  library does; a reply has `content`, `reasoning`, `tool_calls` (OpenAI's form), `finish_reason` and `usage`.
- **Tools and structured output:** a model calls your tools in the format its own chat template defines, and a JSON
  schema (`response_format`) holds a reply to its form, by a grammar, whatever the model.
- **Streaming:** `chatStream` is an async iterable of pieces (`"answer"`, `"reasoning"`, `"tool_call"`); leaving the
  loop stops the generation, and the stream's `reply` holds the whole reply once it ends.
- **Embeddings and reranking:** `model.embed(["text", ...])` gives `Float32Array`s for embedding models (BERT-style
  encoders, Qwen3 Embedding and other pooling models); `model.rerank(query, documents)` scores documents.
- **The Hugging Face Hub:** `Model.pull("org/name:Q4_K_M")` downloads into the Hugging Face cache, shared with
  huggingface_hub (resumed, each file checked), and opens a copy already there without the network.
- **Never in the event loop's way:** models load and generate on threads of their own, not on the thread pool Node's
  file and network calls use; one request runs at a time on a model, and others wait their turn.
- **GPUs without setup:** an NVIDIA GPU is used where there is one; it needs only NVIDIA's driver, no CUDA toolkit.
  `{ device: "cpu" }` keeps to the CPU.
- **Exact or fast:** `{ mode: "exact" }` computes in float32 throughout, the same reply on every machine; `"fast"`,
  the default, rounds activations to 8 bits for speed; `"fp4"` reads prompts in 4 bits on RTX 50 series GPUs.

| `Model` | |
|---|---|
| `Model.open(path, options)` | options: `device`, `mode`, `context`, `gpuMemoryGb`, `chatTemplate`, `thinking`, `id` |
| `Model.pull(name, options)`, `pull(name)` | open by Hub name (the cache first); download (the Hub's latest) |
| `chat(request)`, `chatStream(request)` | a `Promise` of the reply; an async iterable of pieces |
| `embed(input, request)`, `rerank(query, documents, { topN })` | vectors; documents' scores, most relevant first |
| `info` | what the model is: `kind`, `device`, context, warnings |

Errors: `RequestError` for a request the model refuses, with OpenAI's `status`, `type`, `param` and `code`;
`TenslibError` for a model that cannot be opened or run. TypeScript types come with the package.

Native modules for Node 18 and later on Linux (x86-64, AArch64), macOS (Apple silicon and Intel) and Windows; npm
installs the one for your platform.

## What it does not do

Pictures (models that read images run without them here), several requests computed together, and log
probabilities are not in this release. What is not covered is refused with a message that names it.

## The rest of tenslib

tenslib's libraries are written in Rust ([the tenslib organisation](https://github.com/tenslib)); this package gives
Node their models. The same API in Python is [tenslib for Python](https://github.com/tenslib/tenslib-python), and a
server with it is `tensrun serve` ([tensrun](https://github.com/goldnode/tensrun)).

## Checks

`make check`: formatting, the ASCII rule, clippy, the native module built, `tenslib.d.ts` typechecked, and the
tests. The tests write a tiny model with random weights, whose replies say nothing but show what the package does
with them (streams, tool calls, JSON schemas, errors, the Hugging Face cache).

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option. The native modules hold compiled Rust crates under their own licences: THIRD-PARTY-LICENSES.txt.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
