// A tiny model for the tests: a two-block llama of width 32 with seeded random weights, a byte-level vocabulary (a
// token for each of the 256 bytes, so that any text can be written, and "<|end|>", 256, the end of a turn) and a chat
// template of its own. Its replies are nonsense, the same each time; the tests look at what the package does with
// them, not at what they say. (tenslib-python's tests write the same kind of model.)
"use strict"

const fs = require("node:fs")
const os = require("node:os")
const path = require("node:path")

// The GPT-2 byte table: a byte that prints is the character of the same number; the 68 others are U+0100, U+0101,
// ... in their order.
function byteChars() {
  const prints = (b) => (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || (b >= 0xae && b <= 0xff)
  const out = []
  let next = 0x100
  for (let b = 0; b < 256; b++) out.push(prints(b) ? String.fromCharCode(b) : String.fromCharCode(next++))
  return out
}

const TEMPLATE =
  "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}<|end|>{% endfor %}" +
  "{% if add_generation_prompt %}assistant: {% endif %}"

// mulberry32: a small seeded generator, so the weights are the same on every run.
function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function tinyModelBytes(seed = 7) {
  const E = 32, FF = 64, V = 257, BLOCKS = 2, HEADS = 2, CTX = 2048
  const rand = random(seed)
  const parts = []
  const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v); return b }
  const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v)); return b }
  const str = (s) => { const d = Buffer.from(s, "utf8"); return Buffer.concat([u64(d.length), d]) }
  const key = (name, type, payload) => Buffer.concat([str(name), u32(type), payload])
  const tokens = [...byteChars(), "<|end|>"]
  const types = Buffer.alloc(4 * tokens.length)
  tokens.forEach((_, i) => types.writeInt32LE(i === 256 ? 3 : 1, 4 * i))
  const eps = Buffer.alloc(4); eps.writeFloatLE(1e-5)
  const kv = [
    key("general.architecture", 8, str("llama")),
    key("llama.context_length", 4, u32(CTX)),
    key("llama.embedding_length", 4, u32(E)),
    key("llama.block_count", 4, u32(BLOCKS)),
    key("llama.feed_forward_length", 4, u32(FF)),
    key("llama.attention.head_count", 4, u32(HEADS)),
    key("llama.attention.head_count_kv", 4, u32(HEADS)),
    key("llama.attention.layer_norm_rms_epsilon", 6, eps),
    key("tokenizer.ggml.model", 8, str("gpt2")),
    key("tokenizer.ggml.pre", 8, str("qwen2")),
    key("tokenizer.ggml.tokens", 9, Buffer.concat([u32(8), u64(tokens.length), ...tokens.map(str)])),
    key("tokenizer.ggml.token_type", 9, Buffer.concat([u32(5), u64(tokens.length), types])),
    key("tokenizer.ggml.merges", 9, Buffer.concat([u32(8), u64(0)])),
    key("tokenizer.ggml.eos_token_id", 4, u32(256)),
    key("tokenizer.ggml.add_bos_token", 7, Buffer.from([0])),
    key("tokenizer.chat_template", 8, str(TEMPLATE)),
  ]
  // GGUF lists a tensor's sizes innermost first: a matrix of `rows` outputs over `cols` inputs is [cols, rows].
  const shapes = [["token_embd.weight", [E, V]], ["output_norm.weight", [E]], ["output.weight", [E, V]]]
  for (let b = 0; b < BLOCKS; b++) {
    shapes.push(
      [`blk.${b}.attn_norm.weight`, [E]], [`blk.${b}.attn_q.weight`, [E, E]], [`blk.${b}.attn_k.weight`, [E, E]],
      [`blk.${b}.attn_v.weight`, [E, E]], [`blk.${b}.attn_output.weight`, [E, E]], [`blk.${b}.ffn_norm.weight`, [E]],
      [`blk.${b}.ffn_gate.weight`, [E, FF]], [`blk.${b}.ffn_up.weight`, [E, FF]], [`blk.${b}.ffn_down.weight`, [FF, E]],
    )
  }
  const infos = [], blobs = []
  let offset = 0
  for (const [name, dims] of shapes) {
    const count = dims.reduce((a, d) => a * d, 1)
    infos.push(str(name), u32(dims.length), ...dims.map(u64), u32(0), u64(offset))
    const blob = Buffer.alloc(Math.ceil((4 * count) / 32) * 32)
    for (let i = 0; i < count; i++) blob.writeFloatLE(name.endsWith("norm.weight") ? 1 : rand() * 0.5 - 0.25, 4 * i)
    blobs.push(blob)
    offset += blob.length
  }
  let head = Buffer.concat([Buffer.from("GGUF"), u32(3), u64(shapes.length), u64(kv.length), ...kv, ...infos])
  head = Buffer.concat([head, Buffer.alloc((32 - (head.length % 32)) % 32)])
  parts.push(head, ...blobs)
  return Buffer.concat(parts)
}

/** Writes the tiny model to a new temporary folder and returns its path. */
function tinyModel() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "tenslib-node-"))
  const file = path.join(dir, "tiny-llama.gguf")
  fs.writeFileSync(file, tinyModelBytes())
  return file
}

module.exports = { tinyModel }
