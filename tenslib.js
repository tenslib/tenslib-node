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

const fs = require("node:fs")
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

function body(request, pictures) {
  const out = { ...request }
  delete out.stream
  delete out.images
  if (typeof out.messages === "string") out.messages = [{ role: "user", content: out.messages }]
  if (!Array.isArray(out.messages)) {
    throw new TypeError("messages: an array of messages ({ role, content }), or a string for one user message")
  }
  if (pictures.length > 0) out.messages = withPictures(out.messages, pictures)
  return JSON.stringify(out)
}

// The pictures of a request (`images`: files by their paths, or their bytes) as an array.
function images(request) {
  const given = request.images
  if (given === undefined || given === null) return []
  return Array.isArray(given) ? given : [given]
}

// `messages` with pictures' bytes in the last user message, as OpenAI's image_url parts, before what it says.
function withPictures(messages, pictures) {
  const at = messages.findLastIndex ? messages.findLastIndex((m) => m.role === "user") : messages.map((m) => m.role).lastIndexOf("user")
  if (at < 0) throw new TypeError("images: there is no user message to show them with")
  const parts = pictures.map((bytes) => {
    const data = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength)
    const kind = data.subarray(1, 4).toString("latin1") === "PNG" ? "png" : "jpeg"
    return { type: "image_url", image_url: { url: `data:image/${kind};base64,${data.toString("base64")}` } }
  })
  const said = messages[at].content ?? []
  const content = [...parts, ...(typeof said === "string" ? [{ type: "text", text: said }] : said)]
  return messages.map((m, i) => (i === at ? { ...m, content } : m))
}

// A picture's bytes: read from its file without holding the event loop, or those given.
async function pictureBytes(image) {
  if (image instanceof Uint8Array) return image
  if (typeof image === "string" || image instanceof URL) return fs.promises.readFile(image)
  throw new TypeError("images: paths of PNG or JPEG files, or their bytes (Uint8Array)")
}

/** A reply as it is generated: an async iterable of pieces; once it ends, `reply` is the whole reply. */
class Stream {
  // `started` is the native stream, or the promise of one (pictures are read from their files first).
  constructor(started) {
    this._started = started
    this._closed = false
    this.reply = null
    // A stream nobody reads must not end the program over a picture that cannot be read: the reading says so.
    if (started instanceof Promise) started.catch(() => {})
  }

  async *[Symbol.asyncIterator]() {
    const native = await guarded(() => this._started)
    if (this._closed) native.close()
    let finished = false
    try {
      for (;;) {
        const event = await guarded(() => native.next())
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
      if (!finished) native.close()
    }
  }

  /** Stops the generation. */
  close() {
    this._closed = true
    if (this._started instanceof Promise) this._started.then((native) => native.close(), () => {})
    else this._started.close()
  }
}

/**
 * A model being served over HTTP (`model.serve`): `url` is its address, to which OpenAI's clients add `/v1`. As Node's own
 * servers do, it keeps the program running until it is closed.
 */
class Server {
  constructor(native) {
    this._native = native
    // An address of all of them is not one to connect to: this computer's own is.
    this.url = native.address.replace("//0.0.0.0:", "//127.0.0.1:").replace("//[::]:", "//[::1]:")
    this._alive = setInterval(() => {}, 2 ** 30)
  }

  /** Whether it still answers. */
  get running() {
    return this._alive !== null
  }

  /** Stops the server; resolves when it has ended and its port is free. A reply under way ends where it is. */
  async close() {
    clearInterval(this._alive)
    this._alive = null
    await guarded(() => this._native.close())
  }
}
// Whether `host` is an address only this computer can reach.
function thisComputer(host) {
  return /^localhost$/i.test(host) || /^127\.\d+\.\d+\.\d+$/.test(host) || host === "::1"
}

// The projector of the model at `file`: the directory itself, or the projector file beside a GGUF file (of several, the one in 16
// bits, as they are published in more than one format).
async function ownProjector(file) {
  if ((await fs.promises.stat(file)).isDirectory()) return file
  const folder = path.dirname(file)
  const beside = (await fs.promises.readdir(folder)).filter((f) => /mmproj.*\.gguf$/i.test(f)).sort()
  const found = ["bf16", "f16", ""].map((form) => beside.find((f) => f.toLowerCase().includes(form))).find(Boolean)
  if (found) return path.join(folder, found)
  throw new TenslibError(
    `projector: true, and there is no projector file (mmproj-....gguf) beside ${file}. It is published with the model: download it with ` +
      'pull("org/name:mmproj-....gguf") and give its path',
  )
}

/** A model opened in this process. */
class Model {
  constructor(nativeModel, file, id) {
    this._native = nativeModel
    this.path = file
    this.id = id
  }

  /**
   * Opens a GGUF file (the first part of a split one) or a Hugging Face model directory. The options are described in
   * tenslib.d.ts (`ModelOptions`).
   */
  static async open(file, options = {}) {
    const id = options.id ?? path.basename(String(file)).replace(/\.gguf$/, "")
    const settings = { ...options }
    delete settings.id
    if (settings.mtp === true) settings.mtp = 3
    if (settings.mtp === false) delete settings.mtp
    if (settings.expertStore === "auto") delete settings.expertStore
    if (settings.expertStore === "off") settings.expertStore = 0
    if (settings.projector === false) delete settings.projector
    if (settings.projector === true) settings.projector = await ownProjector(String(file))
    const opened = await guarded(() => native.Model.open(String(file), id, JSON.stringify(settings)))
    return new Model(opened, String(file), id)
  }

  /**
   * Opens a model by its name on the Hugging Face Hub (`org/name`, `org/name:Q4_K_M`, `org/name:path/file.gguf`,
   * each with `@revision` if wanted), downloading it into the Hugging Face cache where it is not there already. `onProgress` and
   * `signal` are `pull`'s, the other options `open`'s.
   */
  static async pull(name, options = {}) {
    const { onProgress, signal, ...settings } = options
    const file = await download(name, true, { onProgress, signal })
    return Model.open(file, { id: name, ...settings })
  }

  /**
   * The whole reply to a chat request (OpenAI's fields; `messages` may be a string, one user message; `images`: pictures shown with
   * the last user message).
   */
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
    const pictures = images(request)
    const start = (bytes) => {
      try {
        return this._native.chat(body(request, bytes))
      } catch (e) {
        throw converted(e)
      }
    }
    if (pictures.length === 0) return new Stream(start([]))
    return new Stream(Promise.all(pictures.map(pictureBytes)).then(start))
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

  /**
   * Serves the model over HTTP with OpenAI's API, as `tensrun serve` does, on threads of its own; resolves to the running `Server`.
   * `port` 0 takes a free one. By default only this computer can reach it; another `host` ("0.0.0.0": every address) opens it to
   * others, and should have an `apiKey`. `chatPage`: whether a browser that opens `server.url` gets a page to chat on.
   */
  async serve({ host = "127.0.0.1", port = 8080, apiKey, chatPage = true } = {}) {
    if (apiKey === "") throw new TypeError("apiKey: an empty key (leave it out for none)")
    if (apiKey === undefined && !thisComputer(host)) {
      process.emitWarning(`tenslib serves on ${host} without an apiKey: any computer that can reach this one can use the model`)
    }
    const address = host.includes(":") ? `[${host}]:${port}` : `${host}:${port}`
    return guarded(async () => new Server(this._native.serve(address, apiKey, chatPage)))
  }

  /**
   * Closes the model and frees its memory, the graphics card's too: call it before opening another in its place, as JavaScript frees
   * what is no longer used only when it likes. Replies under way and servers of the model end first; calls after it are refused.
   */
  async close() {
    await guarded(() => this._native.close())
  }

  /** What the model is: `id`, `path`, `kind` ("chat" or "embedding"), `device`, `warnings`, and the engine's report. */
  get info() {
    try {
      return JSON.parse(this._native.info())
    } catch (e) {
      throw converted(e)
    }
  }
}

// `await using model = await Model.open(...)` closes it at the end of its block, and a server too, where Node has that.
if (Symbol.asyncDispose) {
  for (const { prototype } of [Model, Server]) {
    prototype[Symbol.asyncDispose] = function () {
      return this.close()
    }
  }
}

// A Hub name must be text: anything else is the caller's mistake, a TypeError as Node's own calls make it.
function hubName(name) {
  if (typeof name !== "string") throw new TypeError(`a Hugging Face repository name is a string, not ${typeof name}`)
}

async function download(name, cachedFirst, { onProgress, signal } = {}) {
  hubName(name)
  signal?.throwIfAborted()
  const under = new native.Download()
  const stop = () => under.stop()
  signal?.addEventListener("abort", stop, { once: true })
  try {
    return await guarded(() => under.run(name, cachedFirst, onProgress ? (event) => onProgress(JSON.parse(event)) : undefined))
  } catch (e) {
    signal?.throwIfAborted()
    throw e
  } finally {
    signal?.removeEventListener("abort", stop)
  }
}

/**
 * Downloads a model by its Hub name into the Hugging Face cache (the Hub's latest); resolves to the path to open. `onProgress` is
 * called with `{ event, file, done, total }`; an `AbortSignal` as `signal` stops the download, and the next one goes on from there.
 */
async function pull(name, options = {}) {
  return download(name, false, options)
}

module.exports = { Model, Server, Stream, pull, TenslibError, RequestError }
