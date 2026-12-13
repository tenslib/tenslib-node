// tenslib for Node: language models run in your own process.
//
//   const { Model } = require("@goldnode/tenslib")   // or: import { Model } from "@goldnode/tenslib"
//   const model = await Model.open("Qwen3-0.6B-Q8_0.gguf")
//   const reply = await model.chat({ messages: [{ role: "user", content: "Hi" }], max_tokens: 200 })
//   for await (const piece of model.chatStream({ messages: "Tell me a story" })) process.stdout.write(piece.text)
//
// A request takes what OpenAI's chat completions take, by the same names (`max_tokens`, `temperature`, `seed`,
// `stop`, `tools`, `tool_choice`, `response_format`, ...), and a reply has OpenAI's fields. The work is done by the
// Rust library tenslib (index.js loads its native module), through the engine `tensrun serve` uses, on threads of its
// own: the event loop is never held. One request runs at a time on a model, and others wait their turn.
"use strict"

const path = require("node:path")
const native = require("./index.js")

/** A model that cannot be opened or run, or a download that failed. */
class TenslibError extends Error {
  constructor(message) {
    super(message)
    this.name = "TenslibError"
  }
}

/** A request the model refused, as OpenAI's API would refuse it: `status`, `type`, `param`, `code`. */
class RequestError extends TenslibError {
  constructor(message, status = 400, fields = {}) {
    super(message)
    this.name = "RequestError"
    this.status = status
    this.type = fields.type ?? null
    this.param = fields.param ?? null
    this.code = fields.code ?? null
  }
}

// The native module's errors carry JSON (`{"tenslib": "request" | "error", ...}`): made into the classes above.
function converted(e) {
  let data
  try {
    data = JSON.parse(e.message)
  } catch {
    return e
  }
  if (data && data.tenslib === "request") {
    const fields = data.error || {}
    const code = fields.code === null || fields.code === undefined ? null : String(fields.code)
    return new RequestError(fields.message || "the request was refused", data.status, { ...fields, code })
  }
  if (data && data.tenslib === "error") return new TenslibError(data.message)
  return e
}

async function guarded(call) {
  try {
    return await call()
  } catch (e) {
    throw converted(e)
  }
}

function reply(data) {
  return {
    content: data.content || "",
    reasoning: data.reasoning || "",
    tool_calls: data.tool_calls || [],
    finish_reason: data.finish_reason ?? null,
    usage: data.usage || {},
    timings: data.timings || {},
  }
}

function body(request) {
  const out = { ...request }
  delete out.stream
  if (typeof out.messages === "string") out.messages = [{ role: "user", content: out.messages }]
  if (!Array.isArray(out.messages)) {
    throw new TypeError("messages: an array of messages ({ role, content }), or a string for one user message")
  }
  return JSON.stringify(out)
}

/** A reply as it is generated: an async iterable of pieces; once it ends, `reply` is the whole reply. */
class Stream {
  constructor(native) {
    this._native = native
    this.reply = null
  }

  async *[Symbol.asyncIterator]() {
    let finished = false
    try {
      for (;;) {
        const event = await guarded(() => this._native.next())
        if (event === null) break
        const data = JSON.parse(event)
        if (data.reply) {
          this.reply = reply(data.reply)
          finished = true
          break
        }
        const p = data.piece
        yield { kind: p.kind, text: p.text, index: p.index ?? null, id: p.id ?? null, name: p.name ?? null }
      }
    } finally {
      if (!finished) this._native.close()
    }
  }

  /** Stops the generation. */
  close() {
    this._native.close()
  }
}

/** A model opened in this process. */
class Model {
  constructor(nativeModel, file, id) {
    this._native = nativeModel
    this.path = file
    this.id = id
  }

  /**
   * Opens a GGUF file (the first part of a split one) or a Hugging Face model directory. Options: `device`
   * ("auto", "cpu", "cuda", "cuda:N"), `mode` ("fast", "exact", "fp4"), `context`, `gpuMemoryGb`, `chatTemplate`,
   * `thinking`, `id`.
   */
  static async open(file, options = {}) {
    const id = options.id ?? path.basename(String(file)).replace(/\.gguf$/, "")
    const settings = { ...options }
    delete settings.id
    const opened = await guarded(() => native.Model.open(String(file), id, JSON.stringify(settings)))
    return new Model(opened, String(file), id)
  }

  /**
   * Opens a model by its name on the Hugging Face Hub (`org/name`, `org/name:Q4_K_M`, `org/name:path/file.gguf`,
   * each with `@revision` if wanted), downloading it into the Hugging Face cache where it is not there already.
   */
  static async pull(name, options = {}) {
    hubName(name)
    const file = await guarded(() => native.pull(name, true))
    return Model.open(file, { id: name, ...options })
  }

  /** The whole reply to a chat request (OpenAI's fields; `messages` may be a string, one user message). */
  async chat(request) {
    const stream = this.chatStream(request)
    for await (const _ of stream) {
      // The pieces are not wanted, only the whole reply.
    }
    // The native stream ends with the reply or rejects; ending without either would be a fault of this package.
    if (stream.reply === null) throw new TenslibError("the reply ended without an answer")
    return stream.reply
  }

  /** A chat request's reply as it is generated: `for await (const piece of model.chatStream(request))`. */
  chatStream(request) {
    const text = body(request)
    let started
    try {
      started = this._native.chat(text)
    } catch (e) {
      throw converted(e)
    }
    return new Stream(started)
  }

  /** The embedding of each text, in order, as `Float32Array`s. Other fields of OpenAI's embeddings request too. */
  async embed(input, request = {}) {
    // The embeddings are given as Float32Arrays, made from the numbers of OpenAI's "float" form; base64 would be text.
    if (request.encoding_format !== undefined && request.encoding_format !== "float") {
      throw new TypeError(`encoding_format ${JSON.stringify(request.encoding_format)}: embed gives Float32Arrays ("float")`)
    }
    const text = JSON.stringify({ ...request, encoding_format: "float", input })
    const answer = JSON.parse(await guarded(() => this._native.embed(text)))
    return answer.data.sort((a, b) => a.index - b.index).map((item) => Float32Array.from(item.embedding))
  }

  /** The documents' relevance to `query`, most relevant first: `{ index, relevance_score }` each. */
  async rerank(query, documents, options = {}) {
    const request = { query, documents }
    if (options.topN !== undefined) request.top_n = options.topN
    const answer = JSON.parse(await guarded(() => this._native.rerank(JSON.stringify(request))))
    return Array.isArray(answer) ? answer : answer.results
  }

  /** What the model is: `id`, `path`, `kind` ("chat" or "embedding"), `device`, `warnings`, and the engine's report. */
  get info() {
    return JSON.parse(this._native.info())
  }
}

// A Hub name must be text: anything else is the caller's mistake, a TypeError as Node's own calls make it.
function hubName(name) {
  if (typeof name !== "string") throw new TypeError(`a Hugging Face repository name is a string, not ${typeof name}`)
}

/** Downloads a model by its Hub name into the Hugging Face cache (the Hub's latest); resolves to the path to open. */
async function pull(name) {
  hubName(name)
  return guarded(() => native.pull(name, false))
}

module.exports = { Model, Stream, pull, TenslibError, RequestError }
