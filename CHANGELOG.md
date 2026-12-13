# Changelog

## 0.1.0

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
