// tenslib's Model on the tiny model tests/tiny.js writes: what each call gives, the streams, the errors.
"use strict"

const test = require("node:test")
const assert = require("node:assert/strict")
const fs = require("node:fs")
const os = require("node:os")
const path = require("node:path")
const { Model, Server, Stream, pull, RequestError, TenslibError } = require("../tenslib.js")
const { tinyModel } = require("./tiny.js")

const file = tinyModel()
const lookup = {
  type: "function",
  function: {
    name: "lookup",
    description: "Looks a word up.",
    parameters: { type: "object", properties: { q: { type: "string", enum: ["x", "y"] } }, required: ["q"] },
  },
}
// A reply of letters only, which cannot end before max_tokens: the tiny model's random weights may otherwise draw the
// end of a reply early (a request without a seed or temperature 0 is drawn anew each time).
const letters = { grammar: "root ::= [a-z] root" }
let model

test.before(async () => {
  model = await Model.open(file, { device: "cpu" })
})

test("a model opens and says what it is", () => {
  const info = model.info
  assert.equal(info.id, "tiny-llama")
  assert.equal(info.kind, "chat")
  assert.equal(info.device, "cpu")
  assert.equal(info.path, file)
  assert.ok(Array.isArray(info.warnings))
})

test("a reply has OpenAI's fields", async () => {
  const reply = await model.chat({ messages: [{ role: "user", content: "Hello" }], max_tokens: 8, seed: 1 })
  assert.equal(typeof reply.content, "string")
  assert.equal(reply.finish_reason, "length")
  assert.equal(reply.usage.completion_tokens, 8)
  assert.deepEqual(reply.tool_calls, [])
})

test("a string is one user message", async () => {
  const a = await model.chat({ messages: "Hello", max_tokens: 8, temperature: 0 })
  const b = await model.chat({ messages: [{ role: "user", content: "Hello" }], max_tokens: 8, temperature: 0 })
  assert.equal(a.content, b.content)
})

test("the exact mode gives the same reply every time", async () => {
  const exact = await Model.open(file, { device: "cpu", mode: "exact" })
  const replies = new Set()
  for (let i = 0; i < 3; i++) replies.add((await exact.chat({ messages: "Hello", max_tokens: 10, seed: 3 })).content)
  assert.equal(replies.size, 1)
})

test("a stream gives the reply in pieces", async () => {
  const stream = model.chatStream({ messages: "Hello", max_tokens: 12, temperature: 0 })
  assert.ok(stream instanceof Stream)
  const pieces = []
  for await (const piece of stream) pieces.push(piece)
  assert.ok(pieces.length > 0 && pieces.every((p) => p.kind === "answer"))
  assert.equal(pieces.map((p) => p.text).join(""), stream.reply.content)
  const whole = await model.chat({ messages: "Hello", max_tokens: 12, temperature: 0 })
  assert.equal(stream.reply.content, whole.content)
})

test("leaving a stream stops it, and the model answers the next request", async () => {
  const stream = model.chatStream({ messages: "Hello", max_tokens: 200, temperature: 0 })
  for await (const _ of stream) break
  assert.equal(stream.reply, null)
  assert.equal((await model.chat({ messages: "Hello", max_tokens: 4, ...letters })).usage.completion_tokens, 4)
})

test("a JSON schema holds the reply to its form", async () => {
  const schema = { type: "object", properties: { a: { type: "boolean" } }, required: ["a"], additionalProperties: false }
  const reply = await model.chat({
    messages: "Hello", max_tokens: 100, seed: 1,
    response_format: { type: "json_schema", json_schema: { name: "answer", schema } },
  })
  assert.equal(reply.finish_reason, "stop")
  assert.equal(typeof JSON.parse(reply.content).a, "boolean")
})

test("a tool call comes whole and in pieces", async () => {
  const reply = await model.chat({ messages: "Hello", max_tokens: 120, seed: 1, tools: [lookup], tool_choice: "required" })
  assert.equal(reply.finish_reason, "tool_calls")
  assert.equal(reply.tool_calls.length, 1)
  assert.equal(reply.tool_calls[0].function.name, "lookup")
  assert.ok(["x", "y"].includes(JSON.parse(reply.tool_calls[0].function.arguments).q))
  const stream = model.chatStream({ messages: "Hello", max_tokens: 120, seed: 1, tools: [lookup], tool_choice: "required" })
  const pieces = []
  for await (const p of stream) if (p.kind === "tool_call") pieces.push(p)
  assert.equal(pieces[0].name, "lookup")
  assert.ok(pieces[0].id && pieces[0].index === 0)
  assert.ok(pieces.slice(1).every((p) => p.id === null))
  assert.equal(pieces.map((p) => p.text).join(""), stream.reply.tool_calls[0].function.arguments)
})

test("requests made at once are answered one at a time", async () => {
  const replies = await Promise.all([1, 2, 3, 4].map(() => model.chat({ messages: "Hello", max_tokens: 6, temperature: 0 })))
  assert.equal(new Set(replies.map((r) => r.content)).size, 1)
})

test("replies waiting their turn leave Node's thread pool free", async () => {
  // Six replies that never end of themselves (a grammar of letters), each waiting for the one before: a file read
  // made meanwhile must not wait for them (libuv has four threads, and a reply once held one while it waited).
  // 1,500 tokens each (the context holds 2,048): the five before the last take long enough, even on a fast machine,
  // that the read is done well before the last begins.
  const forever = { messages: "Hello", max_tokens: 1500, temperature: 0, grammar: "root ::= [a-z] root" }
  const firsts = []
  const runs = [0, 1, 2, 3, 4, 5].map(async (i) => {
    for await (const _ of model.chatStream(forever)) {
      if (firsts[i] === undefined) firsts[i] = performance.now()
    }
  })
  await new Promise((resolve) => setTimeout(resolve, 20))
  await fs.promises.readFile(file)
  const read = performance.now()
  await Promise.all(runs)
  assert.ok(read < firsts[5], `the read ended at ${read}, after the last reply began (${firsts[5]})`)
})

test("a stream closed while waiting gives no more and no reply", async () => {
  const stream = model.chatStream({ messages: "Hello", max_tokens: 400, grammar: "root ::= [a-z] root" })
  let pieces = 0
  for await (const _ of stream) {
    if (++pieces === 3) stream.close()
  }
  assert.equal(pieces, 3)
  assert.equal(stream.reply, null)
})

test("options of another name or type are refused", async () => {
  await assert.rejects(Model.open(file, { context: "512" }), TenslibError)
  await assert.rejects(Model.open(file, { gpu_memory_gb: 1 }), /unknown field/)
  await assert.rejects(Model.open(file, { context: 0 }), /context 0/)
  await assert.rejects(model.embed(["a"], { encoding_format: "base64" }), TypeError)
  await assert.rejects(pull(123), TypeError)
})

test("a draft guesses ahead and the exact reply is the same", async () => {
  // The model as its own draft. (On the CPU the exact mode may leave a draft unused, and says so.)
  const alone = await Model.open(file, { device: "cpu", mode: "exact" })
  const drafted = await Model.open(file, { device: "cpu", mode: "exact", draft: file, draftMax: 2 })
  const ask = { messages: "Hello", max_tokens: 20, temperature: 0 }
  assert.equal((await drafted.chat(ask)).content, (await alone.chat(ask)).content)
  const without = await Model.open(file, { device: "cpu", mtp: true, expertStore: "off", promptCacheGb: 0.1 })
  assert.ok(without.info.warnings.some((w) => /mtp|next-token/i.test(w)), JSON.stringify(without.info.warnings))
  await assert.rejects(Model.open(file, { draft: "missing.gguf" }), /draft missing.gguf/)
  await assert.rejects(Model.open(file, { draft: file, draftMax: 0 }), /at least one token/)
  await assert.rejects(Model.open(file, { expertStore: -1 }), /expertStore/)
  await assert.rejects(Model.open(file, { expertStore: "some" }), TenslibError)
})

// A PNG of one red pixel.
const red = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mP4z8AAAAMBAQD3A0FDAAAAAElFTkSuQmCC", "base64")

test("pictures reach the model, and a model without a projector refuses them", async () => {
  const picture = path.join(path.dirname(file), "red.png")
  fs.writeFileSync(picture, red)
  for (const images of [red, [red], picture, [picture], new Uint8Array(red)]) {
    // Refused for want of a projector: the picture itself was read and understood.
    await assert.rejects(model.chat({ messages: "What is this?", images, max_tokens: 4 }), (e) => e instanceof RequestError && /projector/.test(e.message))
  }
  await assert.rejects(model.chat({ messages: "What is this?", images: "missing.png" }), /ENOENT/)
  await assert.rejects(model.chat({ messages: "What is this?", images: 7 }), TypeError)
  await assert.rejects(model.chat({ messages: [{ role: "system", content: "Hi" }], images: red }), /no user message/)
  // Closed before its picture was read: nothing comes, and nothing is left behind.
  const stream = model.chatStream({ messages: "What is this?", images: picture })
  stream.close()
  for await (const _ of stream) assert.fail("a piece of a closed stream")
  assert.equal(stream.reply, null)
  await assert.rejects(Model.open(file, { device: "cpu", projector: true }), /mmproj/)
})

// A request to a server: its status and its body as text.
async function ask(server, where, body, key) {
  const headers = { "Content-Type": "application/json", ...(key ? { Authorization: `Bearer ${key}` } : {}) }
  const answer = await fetch(server.url + where, body ? { method: "POST", headers, body: JSON.stringify(body) } : { headers })
  return [answer.status, await answer.text()]
}

test("a served model answers as the model does", async () => {
  const exact = await Model.open(file, { device: "cpu", mode: "exact", id: "tiny" })
  const body = { messages: [{ role: "user", content: "Hello" }], max_tokens: 8, temperature: 0 }
  const server = await exact.serve({ port: 0 })
  assert.ok(server instanceof Server && server.running && /^http:\/\/127\.0\.0\.1:[1-9]\d*$/.test(server.url))
  const [status, text] = await ask(server, "/v1/chat/completions", body)
  assert.equal(status, 200)
  assert.equal(JSON.parse(text).choices[0].message.content, (await exact.chat(body)).content)
  assert.match((await ask(server, "/"))[1], /<html/)
  const port = Number(new URL(server.url).port)
  await assert.rejects(exact.serve({ port }), TenslibError)
  await Promise.all([server.close(), server.close()])
  assert.equal(server.running, false)
  await assert.rejects(ask(server, "/v1/models"))
  // The port is free again, and a key and no page are as asked for.
  const keyed = await exact.serve({ port, apiKey: "secret", chatPage: false })
  assert.equal((await ask(keyed, "/v1/chat/completions", body))[0], 401)
  assert.equal((await ask(keyed, "/v1/chat/completions", body, "secret"))[0], 200)
  assert.equal((await ask(keyed, "/", undefined, "secret"))[0], 404)
  await keyed.close()
  await assert.rejects(exact.serve({ port: 0, apiKey: "" }), TypeError)
})

test("a closed model is gone, and says so", async () => {
  const one = await Model.open(file, { device: "cpu" })
  const stream = one.chatStream({ messages: "Hello", max_tokens: 30, ...letters })
  // A reply under way ends as it would have.
  await Promise.all([one.close(), (async () => { for await (const _ of stream); })()])
  assert.equal(stream.reply.usage.completion_tokens, 30)
  await one.close()
  await assert.rejects(one.chat({ messages: "Hello" }), (e) => e instanceof TenslibError && /closed/.test(e.message))
  await assert.rejects(one.embed("a"), /closed/)
  await assert.rejects(one.serve({ port: 0 }), /closed/)
  assert.throws(() => one.info, TenslibError)
  if (Symbol.asyncDispose) assert.equal(typeof one[Symbol.asyncDispose], "function")
})

test("a server keeps the program running until it is closed", () => {
  const program = `
    const { Model } = require(${JSON.stringify(require.resolve("../tenslib.js"))})
    Model.open(${JSON.stringify(file)}, { device: "cpu" }).then((m) => m.serve({ port: 0 })).then((server) => {
      console.log("serving")
      setTimeout(() => server.close().then(() => console.log("closed")), 300).unref()
    })`
  const run = require("node:child_process").spawnSync(process.execPath, ["-e", program], { encoding: "utf8", timeout: 30000 })
  assert.deepEqual([run.status, run.stdout], [0, "serving\nclosed\n"], run.stderr)
})

test("a refused request is a RequestError with OpenAI's fields", async () => {
  await assert.rejects(model.chat({ messages: [{ role: "user" }] }), (e) => {
    assert.ok(e instanceof RequestError && e instanceof TenslibError)
    assert.equal(e.status, 400)
    assert.equal(e.type, "invalid_request_error")
    assert.equal(e.param, "messages[0]")
    return true
  })
  await assert.rejects(model.embed(["a"]), RequestError)
  assert.throws(() => model.chatStream({ messages: { role: "user" } }), TypeError)
})

test("what cannot be opened is said", async () => {
  await assert.rejects(Model.open(path.join(os.tmpdir(), "no-such-model.gguf")), TenslibError)
  await assert.rejects(Model.open(file, { device: "tpu" }), /device/)
  await assert.rejects(Model.open(file, { mode: "fastest" }), /mode/)
  const broken = path.join(path.dirname(file), "broken.gguf")
  fs.writeFileSync(broken, Buffer.concat([Buffer.from("GGUF"), Buffer.alloc(20)]))
  await assert.rejects(Model.open(broken), TenslibError)
})

test("a model opens by its Hub name from the cache, without the network", async () => {
  const commit = "0123456789abcdef0123456789abcdef01234567"
  const hub = fs.mkdtempSync(path.join(os.tmpdir(), "tenslib-node-hub-"))
  const repo = path.join(hub, "models--tens-test--tiny")
  fs.mkdirSync(path.join(repo, "refs"), { recursive: true })
  fs.writeFileSync(path.join(repo, "refs", "main"), commit)
  const snapshot = path.join(repo, "snapshots", commit)
  fs.mkdirSync(snapshot, { recursive: true })
  fs.copyFileSync(file, path.join(snapshot, "tiny-F32.gguf"))
  process.env.HF_HUB_CACHE = hub
  process.env.HF_HUB_OFFLINE = "1"
  try {
    const pulled = await Model.pull("tens-test/tiny:F32", { device: "cpu" })
    assert.equal(pulled.path, path.join(snapshot, "tiny-F32.gguf"))
    assert.equal(pulled.id, "tens-test/tiny:F32")
    assert.equal((await pulled.chat({ messages: "Hello", max_tokens: 3, ...letters })).usage.completion_tokens, 3)
    await assert.rejects(pull("not a repository name"), RequestError)
    const stopped = AbortSignal.abort(new Error("changed my mind"))
    await assert.rejects(Model.pull("tens-test/tiny:F32", { signal: stopped }), /changed my mind/)
  } finally {
    delete process.env.HF_HUB_CACHE
    delete process.env.HF_HUB_OFFLINE
  }
})
