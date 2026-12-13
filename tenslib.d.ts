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
  [field: string]: unknown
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
  /** "auto" (the first NVIDIA GPU where there is one, else the CPU), "cpu", "cuda" or "cuda:N". */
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
  static pull(name: string, options?: ModelOptions): Promise<Model>
  chat(request: ChatRequest): Promise<Reply>
  chatStream(request: ChatRequest): Stream
  embed(input: string | string[], request?: Record<string, unknown>): Promise<Float32Array[]>
  rerank(query: string, documents: string[], options?: { topN?: number }): Promise<{ index: number; relevance_score: number }[]>
  readonly info: Record<string, unknown>
}

/** Downloads a model by its Hub name into the Hugging Face cache; resolves to the path to open. */
export declare function pull(name: string): Promise<string>

/** A model that cannot be opened or run, or a download that failed. */
export declare class TenslibError extends Error {}

/** A request the model refused, with OpenAI's error fields. */
export declare class RequestError extends TenslibError {
  status: number
  type: string | null
  param: string | null
  code: string | null
}
