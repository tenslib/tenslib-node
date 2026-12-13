# Changelog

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
