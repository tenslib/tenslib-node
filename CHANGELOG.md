# Changelog

## 0.2.0

Built on tenslib 0.6.5 (0.1.2 had tenslib 0.1.0). What that brings, in short; tenslib's own changelog has the figures:

- **Apple silicon Macs use their own graphics** (Metal). `device: "metal"` asks for it, and `"auto"` takes it where it is there.
- **Pictures**: `images` in a chat request, as files or bytes, or OpenAI's `image_url` parts with the picture inside. The model is opened with `projector: true`
  (its own), or the path of its projector file.
- **A server**: `model.serve({ port: 8080 })` gives other programs OpenAI's API, as `tensrun serve` does, from the model you have open. `promptCacheGb` keeps other
  conversations in memory, for a server with several.
- **`model.close()`** frees a model's memory, the graphics card's too, when you say so. JavaScript would otherwise do it at a time of its own choosing.
- **Downloads report their progress and can be stopped**: `onProgress` and an `AbortSignal` as `signal`, for `pull` and `Model.pull`.
- **Mixtures of experts larger than the graphics card are much faster**: the card keeps the experts a reply is using (`expertStore` sets how much memory they get), and long
  prompts are read a block of the model at a time.
- **Guessing ahead** with a smaller model (`draft`, `draftMax`) or with the model's own block for it (`mtp`).
- New models: NemoChonk Nano, and gemma-4-12B-it from its Hugging Face directory. Many that ran before are much faster.
- In the fast mode a reply can differ from 0.1.2's in its wording. The exact mode's are the same, but for Spark X2.5's: it now follows its publisher's model more
  closely.
- Fixed: tool calls of the Gemma 4 models. A tool without parameters failed the request, and an object or a list among the arguments came out cut off.
- Fixed: on Windows a downloaded model was stored twice, unless Developer Mode was on. Downloads of open models also failed where the computer held an expired
  Hugging Face token.

## 0.1.2

The same package as 0.1.1, published again under the maintainer's new contact address; 0.1.1 is withdrawn from npm.
`repository.url` in package.json is in the form npm writes (`git+https://...git`).

## 0.1.1

The first version on npm, as `@goldnode/tenslib` (`npm install @goldnode/tenslib`): npm refused the name `tenslib` as
too like another package's. Its platform packages are `@goldnode/tenslib-<platform>`. The package is 0.1.0's, with the
tests and the release workflow as they were made to pass on GitHub's machines.

## 0.1.0

0.1.0 was tagged and released on GitHub, but not published on npm under its name (its platform packages, published as
`@tenslib/tenslib-<platform>`, are not used).


The first version: language models run in process (tenslib 0.1, through tensserve's engine, the path `tensrun serve`
takes), with the API of tenslib for Python.

- `Model.open`: a GGUF file or a Hugging Face model directory, on the CPU or an NVIDIA GPU (`device`), in the fast,
  exact or fp4 mode (`mode`), with `context`, `gpuMemoryGb`, `chatTemplate` and `thinking`; an option of another
  name or type is refused.
- `chat` and `chatStream`: OpenAI's chat completion request by its field names; the reply, or an async iterable of
  pieces. Tools and JSON schemas as the server takes them. Leaving a stream stops its reply.
- `embed` and `rerank`, for embedding models (encoders and pooling models) and rerankers.
- `Model.pull` and `pull`: models by their Hugging Face Hub names, downloaded into the cache huggingface_hub shares.
- `TenslibError`, and `RequestError` with OpenAI's error fields; TypeScript types (`tenslib.d.ts`).
