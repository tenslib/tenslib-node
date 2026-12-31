// The package's types in use: compiled by `make types` and never run.
import { Model, pull, type DownloadProgress, type Reply } from "../tenslib.js"

export async function program(bytes: Uint8Array): Promise<Reply> {
  const stop = new AbortController()
  await pull("org/name:Q4_K_M", { signal: stop.signal, onProgress: (p: DownloadProgress) => console.log(p.file, p.done, p.total) })
  const model = await Model.pull("org/name", { signal: stop.signal, device: "metal", projector: true, expertStore: "off", mtp: 2 })
  const server = await model.serve({ port: 0, apiKey: "secret" })
  console.log(server.url.length, server.running)
  await server.close()
  for await (const piece of model.chatStream({ messages: "Hi", images: new URL("file:///cat.png") })) console.log(piece.text)
  // @ts-expect-error an option of another name
  await Model.open("model.gguf", { gpuMemory: 6 })
  // @ts-expect-error a picture is not a number
  await model.chat({ messages: "Hi", images: 7 })
  const reply = await model.chat({ messages: "Hi", images: ["cat.png", bytes] })
  await model.close()
  return reply
}
