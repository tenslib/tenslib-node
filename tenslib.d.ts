// Types of tenslib.js, the package's API. (index.d.ts, which napi-rs writes, types the native module beneath it.)

/** A message of a conversation, as OpenAI's chat completions take it. */
export interface Message {
  role: "system" | "user" | "assistant" | "tool" | string
  content?: string | null | unknown[]
  tool_calls?: ToolCall[]
  tool_call_id?: string
  [field: string]: unknown
}

/** A call of a tool by the model, in OpenAI's form. */
export interface ToolCall {
  id: string
  type: "function"
  function: { name: string; arguments: string }
}

/** A chat request: OpenAI's chat completion fields by their names; `messages` may be one user message's text. */
export interface ChatRequest {
  messages: Message[] | string
  max_tokens?: number
  max_completion_tokens?: number
  temperature?: number
  top_p?: number
  seed?: number
  stop?: string | string[]
  tools?: unknown[]
  tool_choice?: unknown
  response_format?: unknown
  /** Pictures shown with the last user message, for a model that can see: PNG or JPEG files by their paths, or their bytes. */
  images?: Image | Image[]
  [field: string]: unknown
}

// `URL` and `AbortSignal` are described here by what is used of them, so that these types need neither Node's (@types/node) nor a
// browser's: a program that has them passes its own.

/** A picture: a PNG or JPEG file's path or `file:` `URL`, or its bytes (a `Buffer` is one). */
export type Image = string | { readonly href: string; readonly protocol: string } | Uint8Array

/** An `AbortSignal`, as `new AbortController().signal` is one. */
export interface Signal {
  readonly aborted: boolean
  throwIfAborted(): void
  addEventListener(type: "abort", listener: () => void, options?: { once?: boolean }): void
  removeEventListener(type: "abort", listener: () => void): void
}

/** A whole reply. */
export interface Reply {
  content: string
  /** What a reasoning model thought first; empty otherwise. */
  reasoning: string
  tool_calls: ToolCall[]
  finish_reason: "stop" | "length" | "tool_calls" | string | null
  usage: { prompt_tokens?: number; completion_tokens?: number; total_tokens?: number; [field: string]: unknown }
  timings: Record<string, unknown>
}

/** A piece of a reply as it is generated. For a tool call, `text` is more of its arguments' JSON text. */
export interface Piece {
  kind: "answer" | "reasoning" | "tool_call"
  text: string
  index: number | null
  id: string | null
  name: string | null
}

/** How a model is run. */
export interface ModelOptions {
  /** "auto" (the first NVIDIA GPU, or an Apple silicon Mac's own, where there is one, else the CPU), "cpu", "cuda", "cuda:N" or "metal". */
  device?: string
  /** "fast" (the default), "exact" (float32 throughout: the same reply on every machine) or "fp4". */
  mode?: "fast" | "exact" | "fp4"
  /** The context length in tokens (default: the model's, fitted to the GPU). */
  context?: number
  /** The most GPU memory for the weights, in GiB. */
  gpuMemoryGb?: number
  /** A Jinja chat template in place of the model's own. */
  chatTemplate?: string
  /** Whether a reasoning model reasons when a request does not say (default: its template's choice). */
  thinking?: boolean
  /** The model's name in replies (default: the file or directory name). */
  id?: string
  /**
   * With it, a model that can sees pictures: its projector file (`mmproj-....gguf`), or `true` for its own (the one beside a GGUF
   * file; a Hugging Face directory holds its own).
   */
  projector?: string | boolean
  /** A smaller model of the same family that guesses ahead for this one (its path). */
  draft?: string
  /** The most tokens `draft` guesses at a time (3). */
  draftMax?: number
  /** The model's own block for guessing ahead, where its file has one: `true`, or how many tokens at a time. */
  mtp?: boolean | number
  /** For a mixture of experts larger than the GPU, the GPU memory for the experts in use: "auto", "off" or GiB. */
  expertStore?: "auto" | "off" | number
  /** Memory, in GiB, that remembers other conversations, for a model that goes back and forth between several (0). */
  promptCacheGb?: number
}

/** What a download reports: `done` and `total` bytes of `file` while it is received (`total` where the Hub says). */
export interface DownloadProgress {
  event: "have" | "receiving" | "received"
  file: string
  done?: number
  total?: number | null
}

/** How a download goes. */
export interface DownloadOptions {
  onProgress?: (progress: DownloadProgress) => void
  /** Stops the download when aborted; the next one goes on from there. */
  signal?: Signal
}

/** Where a model is served, and to whom. */
export interface ServeOptions {
  /** The address to listen on (default "127.0.0.1": this computer alone). */
  host?: string
  /** The port (default 8080); 0 takes a free one. */
  port?: number
  /** A key every request must carry (`Authorization: Bearer ...`). */
  apiKey?: string
  /** Whether a browser that opens `server.url` gets a page to chat on (default true). */
  chatPage?: boolean
}

/** A model being served over HTTP with OpenAI's API. It keeps the program running until it is closed. */
export declare class Server {
  /** Its address, to which OpenAI's clients add `/v1`. */
  readonly url: string
  /** Whether it still answers. */
  readonly running: boolean
  /** Stops the server; resolves when its port is free. */
  close(): Promise<void>
}

/** A reply as it is generated. */
export declare class Stream implements AsyncIterable<Piece> {
  /** The whole reply, once the iteration has ended; null before, and if it was stopped. */
  reply: Reply | null
  [Symbol.asyncIterator](): AsyncIterator<Piece>
  /** Stops the generation. */
  close(): void
}

/** A model opened in this process. */
export declare class Model {
  readonly path: string
  readonly id: string
  static open(path: string, options?: ModelOptions): Promise<Model>
  static pull(name: string, options?: ModelOptions & DownloadOptions): Promise<Model>
  chat(request: ChatRequest): Promise<Reply>
  chatStream(request: ChatRequest): Stream
  embed(input: string | string[], request?: Record<string, unknown>): Promise<Float32Array[]>
  rerank(query: string, documents: string[], options?: { topN?: number }): Promise<{ index: number; relevance_score: number }[]>
  serve(options?: ServeOptions): Promise<Server>
  /**
   * Closes the model and frees its memory. Call it before opening another in its place: JavaScript frees what is no longer used only when it
   * likes. `await using` does it at the end of a block.
   */
  close(): Promise<void>
  readonly info: Record<string, unknown>
}

/** Downloads a model by its Hub name into the Hugging Face cache; resolves to the path to open. */
export declare function pull(name: string, options?: DownloadOptions): Promise<string>

/** A model that cannot be opened or run, or a download that failed. */
export declare class TenslibError extends Error {}

/** A request the model refused, with OpenAI's error fields. */
export declare class RequestError extends TenslibError {
  status: number
  type: string | null
  param: string | null
  code: string | null
}
