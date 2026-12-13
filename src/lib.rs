//! # tenslib for Node: the native module
//!
//! The compiled half of the npm package `tenslib`; `tenslib.js` is the half people import. A model is opened in
//! this process and answers what OpenAI's chat completions, embeddings and reranking endpoints answer, through
//! tensserve's engine: the path `tensrun serve` takes, so tools, JSON schemas, grammars, reasoning and streaming
//! behave as they do there.
//!
//! ```text
//!   tenslib.js            Model, Stream, pull, TenslibError, RequestError: objects to JSON and back
//!     | JSON text
//!     v
//!   this module           Model (a Backend), ChatStream (a thread and a queue), pull; each slow call on a
//!                         thread of its own, settling a promise, so that the event loop is never held
//!     v
//!   tensserve::Engine     a tenslib Session: chat, embeddings, reranking
//!   tensserve::EmbeddingEngine  a tenslib Encoder (BERT-style models): embeddings, reranking
//! ```
//!
//! Requests and replies cross as JSON text, read into tensapi's types and written from them. An error's message is
//! JSON too, `{"tenslib": "request" | "error", ...}`, which `tenslib.js` turns into a `RequestError` (a refused
//! request, with OpenAI's error fields) or a `TenslibError`.
//!
//! A chat runs on a thread of its own and puts its events in a queue shared with JavaScript; `ChatStream.next`
//! takes the next one, or leaves a promise that the chat's thread settles when its event comes. No thread waits for a
//! `next()`, and none of libuv's thread pool is used: its four threads are what Node's file, DNS and crypto calls run
//! on, and a stream waiting on one per reply held them all once a few replies were queued. `close` sets the cancel
//! flag the engine's callback reads (the engine ends the reply at its next token) and settles every waiting `next()`
//! with null.
//!
//! A panic in the library becomes an error: on the slow calls' threads a `TenslibError`, on a chat's thread a
//! refused reply (500). Uncaught, it would end the whole Node process, since napi-rs does not catch one there.

use std::collections::VecDeque;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use napi::bindgen_prelude::*;
use napi::{Env, JsDeferred};
use napi_derive::napi;
use serde::Deserialize;
use serde_json::{Value, json};
use tenslib::hub::{Environment, Hub, HubRef, Located};
use tenslib::session::{DeviceChoice, LOOKUP_TOKENS, Session, SessionOptions};
use tensserve::tensapi::chat::ChatRequest;
use tensserve::tensapi::embeddings::EmbeddingRequest;
use tensserve::tensapi::rerank::RerankRequest;
use tensserve::{Backend, EmbeddingEngine, Engine, Failure, Piece};

/// A `TenslibError` for `tenslib.js`: the message as JSON.
fn error(message: impl Into<String>) -> Error {
    Error::from_reason(json!({"tenslib": "error", "message": message.into()}).to_string())
}

/// A `RequestError` for `tenslib.js`: the status and OpenAI's error object, as JSON.
fn refused(status: u16, error_object: &Value) -> Error {
    Error::from_reason(json!({"tenslib": "request", "status": status, "error": error_object}).to_string())
}

/// A refused request as the status and OpenAI's error object.
fn failure_parts(failure: &Failure) -> (u16, Value) {
    (failure.status, serde_json::to_value(&*failure.error).unwrap_or(Value::Null))
}

/// A request that could not be read, refused as the server refuses it (400, `invalid_request_error`).
fn unreadable(what: &str, e: &serde_json::Error) -> Error {
    let (status, object) = failure_parts(&Failure::invalid(None, format!("the {what} could not be read: {e}")));
    refused(status, &object)
}

/// What a panic said, for the error that takes its place.
fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    match (panic.downcast_ref::<&str>(), panic.downcast_ref::<String>()) {
        (Some(text), _) => (*text).to_string(),
        (_, Some(text)) => text.clone(),
        _ => "a panic".to_string(),
    }
}

/// A promise's settling end, which any thread may hold and settle; the value is made on the JavaScript thread.
type Settle<T> = JsDeferred<T, Box<dyn FnOnce(Env) -> Result<T> + Send>>;

/// Settles `deferred` with `result`.
fn settle<T: ToNapiValue + Send + 'static>(deferred: Settle<T>, result: Result<T>) {
    match result {
        Ok(value) => deferred.resolve(Box::new(move |_| Ok(value))),
        Err(e) => deferred.reject(e),
    }
}

/// Runs `work` on a thread of its own, and returns the promise its result settles: the slow calls (opening a model,
/// embeddings, reranking, downloads) wait there, never on libuv's thread pool, whose few threads Node's own file,
/// network and crypto calls need. A panic is caught and becomes a `TenslibError`.
fn on_thread<T: ToNapiValue + Send + 'static>(
    env: &Env,
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<Object<'_>> {
    let (deferred, promise) = env.create_deferred::<T, Box<dyn FnOnce(Env) -> Result<T> + Send>>()?;
    std::thread::Builder::new()
        .name("tenslib".to_string())
        .spawn(move || {
            let result = std::panic::catch_unwind(AssertUnwindSafe(work))
                .unwrap_or_else(|panic| Err(error(format!("tenslib failed: {}", panic_message(&*panic)))));
            settle(deferred, result);
        })
        .map_err(|e| error(format!("cannot start a thread: {e}")))?;
    Ok(promise)
}

/// How a model is run: `Model.open`'s options (JSON, camelCase), read strictly: a name it does not know, or a value
/// of another type, is refused rather than passed over.
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Options {
    device: Option<String>,
    mode: Option<String>,
    context: Option<u32>,
    gpu_memory_gb: Option<f64>,
    chat_template: Option<String>,
    thinking: Option<bool>,
}

/// How a model is run, checked.
struct Opening {
    device: DeviceChoice,
    mode: String,
    context: Option<usize>,
    gpu_weight_bytes: Option<u64>,
    chat_template: Option<String>,
    thinking: Option<bool>,
}

impl Opening {
    fn read(options: &str) -> std::result::Result<Self, String> {
        let options: Options =
            serde_json::from_str(options).map_err(|e| format!("Model.open's options could not be read: {e}"))?;
        let device = match options.device.as_deref().unwrap_or("auto") {
            "auto" => DeviceChoice::Auto,
            "cpu" => DeviceChoice::Cpu,
            "cuda" => DeviceChoice::Cuda(0),
            name => name
                .strip_prefix("cuda:")
                .and_then(|n| n.parse().ok())
                .map(DeviceChoice::Cuda)
                .ok_or_else(|| format!("device {name:?}: auto, cpu, cuda or cuda:N"))?,
        };
        let gpu_weight_bytes = match options.gpu_memory_gb {
            Some(gib) if gib.is_finite() && gib >= 0.0 => Some((gib * f64::from(1u32 << 30)) as u64),
            Some(gib) => return Err(format!("gpuMemoryGb {gib} is not an amount of memory")),
            None => None,
        };
        if options.context == Some(0) {
            return Err("context 0: a model needs a context of at least one token".to_string());
        }
        Ok(Opening {
            device,
            mode: options.mode.unwrap_or_else(|| "fast".to_string()),
            context: options.context.map(|n| n as usize),
            gpu_weight_bytes,
            chat_template: options.chat_template,
            thinking: options.thinking,
        })
    }
}

/// What an opened model is, for `Model.info`.
pub struct About {
    kind: &'static str,
    device: String,
    warnings: Vec<String>,
}

/// Opens `path` as tensrun does: a BERT-style encoder (embeddings and reranking only) as an [`EmbeddingEngine`], any
/// other model as a session in an [`Engine`] that answers chat, embeddings (a model that pools) and reranking (a
/// model made for it).
fn open(path: &Path, id: &str, how: &Opening) -> std::result::Result<(Arc<dyn Backend>, About), String> {
    let precision = match how.mode.as_str() {
        "fast" | "fp4" => tenslib::model::Precision::Fast,
        "exact" => tenslib::model::Precision::Exact,
        mode => return Err(format!("mode {mode:?}: fast, exact or fp4")),
    };
    let q8 = tenslib::model::kv_cache::CacheType::Q8_0;
    let options = SessionOptions {
        device: how.device,
        n_ctx: how.context,
        gpu_weight_bytes: how.gpu_weight_bytes,
        chat_template: how.chat_template.clone(),
        precision,
        fp4_prompts: how.mode == "fp4",
        // As tensrun: prompt lookup and draft tables propose, and the cache is Q8_0 where it can be (F16, quietly,
        // where it cannot). The replies are the model's own either way.
        lookup: Some(LOOKUP_TOKENS),
        cache_types: (q8, q8),
        cache_types_preferred: true,
        ..SessionOptions::default()
    };
    let encoder = if path.is_dir() {
        if tenslib::encoder::is_directory_encoder(path) {
            Some(tenslib::encoder::Encoder::open(path, &options.read).map_err(|e| e.to_string())?)
        } else {
            None
        }
    } else if path.extension().is_some_and(|e| e == "gguf") {
        let file = tenslib::formats::gguf::read_file(path, &options.read).map_err(|e| e.to_string())?;
        if tenslib::encoder::Encoder::is_encoder(&file) {
            Some(tenslib::encoder::Encoder::from_file(&file, path).map_err(|e| e.to_string())?)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(mut encoder) = encoder {
        let device = encoder.place_on(how.device).map_err(|e| e.to_string())?;
        let reranking = encoder.can_rerank();
        let about = About { kind: "embedding", device, warnings: Vec::new() };
        return Ok((Arc::new(EmbeddingEngine::new(encoder, id).reranking(reranking)), about));
    }
    let session = Session::open(path, options).map_err(|e| e.to_string())?;
    let about = About { kind: "chat", device: session.device().to_string(), warnings: session.warnings().to_vec() };
    let engine = Engine::new(session, id).thinking(how.thinking).embeddings(true).reranking(true);
    Ok((Arc::new(engine), about))
}

/// A model opened in this process.
#[napi]
pub struct Model {
    backend: Arc<dyn Backend>,
    id: String,
    path: PathBuf,
    about: About,
}

#[napi]
impl Model {
    /// Opens the model at `path` (a GGUF file, the first part of a split one, or a Hugging Face model directory) as
    /// `id`, with `options` as JSON (`device`, `mode`, `context`, `gpuMemoryGb`, `chatTemplate`, `thinking`), on a
    /// thread of its own.
    ///
    /// # Errors
    ///
    /// None here: the promise is rejected when the model cannot be opened.
    #[napi(ts_return_type = "Promise<Model>")]
    pub fn open(env: &Env, path: String, id: String, options: String) -> Result<Object<'_>> {
        on_thread(env, move || {
            let path = PathBuf::from(path);
            if !path.exists() {
                return Err(error(format!("{}: no such file or directory", path.display())));
            }
            let how = Opening::read(&options).map_err(error)?;
            let (backend, about) = open(&path, &id, &how).map_err(error)?;
            Ok(Model { backend, id, path, about })
        })
    }

    /// Starts a chat completion for the request (`ChatRequest` as JSON text): a [`ChatStream`] that gives its
    /// pieces and then its reply.
    ///
    /// # Errors
    ///
    /// A request that cannot be read (a `RequestError`), or a thread that cannot be started.
    #[napi]
    pub fn chat(&self, request: String) -> Result<ChatStream> {
        let mut request: ChatRequest = serde_json::from_str(&request).map_err(|e| unreadable("request", &e))?;
        if request.model.is_empty() {
            request.model.clone_from(&self.id);
        }
        let shared = Arc::new(Mutex::new(Shared::default()));
        let cancel = Arc::new(AtomicBool::new(false));
        let backend = Arc::clone(&self.backend);
        let (sink, stop) = (Arc::clone(&shared), Arc::clone(&cancel));
        std::thread::Builder::new()
            .name("tenslib-chat".to_string())
            .spawn(move || {
                let mut event = |piece: Piece<'_>| -> bool {
                    if stop.load(Ordering::Relaxed) {
                        return false;
                    }
                    let out = match piece {
                        Piece::Reasoning(text) => json!({"kind": "reasoning", "text": text}),
                        Piece::Answer(text) => json!({"kind": "answer", "text": text}),
                        Piece::ToolCall { index, opening, arguments } => json!({
                            "kind": "tool_call",
                            "text": arguments,
                            "index": index,
                            "id": opening.map(|o| o.0),
                            "name": opening.map(|o| o.1),
                        }),
                        // A piece a later tensserve adds: not given until this package knows it.
                        _ => return true,
                    };
                    deliver(&sink, Event::Piece(out.to_string()))
                };
                let result = std::panic::catch_unwind(AssertUnwindSafe(|| backend.chat(&request, &mut event)));
                let done = match result {
                    Ok(Ok(reply)) => Ok(json!({
                        "content": reply.content,
                        "reasoning": reply.reasoning,
                        "tool_calls": reply.tool_calls,
                        "finish_reason": reply.finish_reason,
                        "usage": reply.usage,
                        "timings": reply.timings,
                    })
                    .to_string()),
                    Ok(Err(failure)) => Err(failure_parts(&failure)),
                    Err(panic) => {
                        Err(failure_parts(&Failure::server(format!("the model failed: {}", panic_message(&*panic)))))
                    }
                };
                deliver(&sink, Event::Done(done));
            })
            .map_err(|e| error(format!("cannot start the reply's thread: {e}")))?;
        Ok(ChatStream { shared, cancel })
    }

    /// The embeddings of a request (`EmbeddingRequest` as JSON text), as OpenAI's response in JSON text.
    ///
    /// # Errors
    ///
    /// A request that cannot be read; the model's refusal rejects the promise.
    #[napi(ts_return_type = "Promise<string>")]
    pub fn embed<'env>(&self, env: &'env Env, request: String) -> Result<Object<'env>> {
        let mut request: EmbeddingRequest = serde_json::from_str(&request).map_err(|e| unreadable("request", &e))?;
        if request.model.is_empty() {
            request.model.clone_from(&self.id);
        }
        let backend = Arc::clone(&self.backend);
        on_thread(env, move || match backend.embed(&request) {
            Ok(response) => serde_json::to_string(&response).map_err(|e| error(e.to_string())),
            Err(failure) => {
                let (status, object) = failure_parts(&failure);
                Err(refused(status, &object))
            }
        })
    }

    /// The scores of a reranking request (`RerankRequest` as JSON text), as the answer in JSON text.
    ///
    /// # Errors
    ///
    /// A request that cannot be read; the model's refusal rejects the promise.
    #[napi(ts_return_type = "Promise<string>")]
    pub fn rerank<'env>(&self, env: &'env Env, request: String) -> Result<Object<'env>> {
        let mut request: RerankRequest = serde_json::from_str(&request).map_err(|e| unreadable("request", &e))?;
        if request.model.is_empty() {
            request.model.clone_from(&self.id);
        }
        let backend = Arc::clone(&self.backend);
        on_thread(env, move || match backend.rerank(&request) {
            Ok(answer) => serde_json::to_string(&answer).map_err(|e| error(e.to_string())),
            Err(failure) => {
                let (status, object) = failure_parts(&failure);
                Err(refused(status, &object))
            }
        })
    }

    /// What the model is, as JSON text: the engine's description, and `id`, `path`, `kind` (`chat` or
    /// `embedding`), `device` and `warnings`.
    #[napi]
    pub fn info(&self) -> String {
        let mut info = self.backend.info();
        if !info.is_object() {
            info = json!({});
        }
        if let Some(object) = info.as_object_mut() {
            object.insert("id".to_string(), json!(self.id));
            object.insert("path".to_string(), json!(self.path.display().to_string()));
            object.insert("kind".to_string(), json!(self.about.kind));
            object.insert("device".to_string(), json!(self.about.device));
            object.insert("warnings".to_string(), json!(self.about.warnings));
        }
        info.to_string()
    }
}

/// What the reply's thread sends: a piece (JSON text), then the reply (JSON text) or the refusal.
enum Event {
    Piece(String),
    Done(std::result::Result<String, (u16, Value)>),
}

/// A stream's state, shared by the reply's thread and JavaScript: the events not yet asked for, the `next()` calls
/// waiting for one, and whether the reply has ended (its last event given) or been closed.
#[derive(Default)]
struct Shared {
    events: VecDeque<Event>,
    waiting: VecDeque<Settle<Option<String>>>,
    /// The reply's last event has been given (or queued): nothing comes after it.
    ended: bool,
    /// `close()` was called: every `next()` gives null from now on.
    closed: bool,
}

/// Gives `event` to the oldest waiting `next()`, or keeps it for the next one; whether the reply should go on.
fn deliver(shared: &Mutex<Shared>, event: Event) -> bool {
    let mut state = shared.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed {
        return false;
    }
    if matches!(event, Event::Done(_)) {
        state.ended = true;
    }
    match state.waiting.pop_front() {
        Some(deferred) => give(deferred, event),
        None => state.events.push_back(event),
    }
    true
}

/// Settles a `next()` with `event`: `{"piece": ...}`, `{"reply": ...}`, or the refusal.
fn give(deferred: Settle<Option<String>>, event: Event) {
    match event {
        Event::Piece(piece) => settle(deferred, Ok(Some(format!("{{\"piece\":{piece}}}")))),
        Event::Done(Ok(reply)) => settle(deferred, Ok(Some(format!("{{\"reply\":{reply}}}")))),
        Event::Done(Err((status, object))) => settle(deferred, Err(refused(status, &object))),
    }
}

/// A chat reply under way. `next()` gives each event as JSON text: `{"piece": {...}}` for a piece, then
/// `{"reply": {...}}` at the end, after which (and after `close()`) it gives `null`. No thread waits for a `next()`:
/// the reply's thread settles it when its event comes.
#[napi]
pub struct ChatStream {
    shared: Arc<Mutex<Shared>>,
    cancel: Arc<AtomicBool>,
}

#[napi]
impl ChatStream {
    /// The next event as JSON text (`{"piece": ...}` or `{"reply": ...}`), or null once the reply has been given or
    /// the stream closed.
    ///
    /// # Errors
    ///
    /// None here: a refused request rejects the promise.
    #[napi(ts_return_type = "Promise<string | null>")]
    pub fn next<'env>(&self, env: &'env Env) -> Result<Object<'env>> {
        let (deferred, promise) =
            env.create_deferred::<Option<String>, Box<dyn FnOnce(Env) -> Result<Option<String>> + Send>>()?;
        let mut state = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            settle(deferred, Ok(None));
        } else if let Some(event) = state.events.pop_front() {
            give(deferred, event);
        } else if state.ended {
            settle(deferred, Ok(None));
        } else {
            state.waiting.push_back(deferred);
        }
        Ok(promise)
    }

    /// Stops the reply: the engine ends it at its next token, and every `next()`, waiting or to come, gives null.
    #[napi]
    pub fn close(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        let waiting = {
            let mut state = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            state.closed = true;
            state.events.clear();
            std::mem::take(&mut state.waiting)
        };
        for deferred in waiting {
            settle(deferred, Ok(None));
        }
    }
}

impl Drop for ChatStream {
    fn drop(&mut self) {
        self.close();
    }
}

/// Finds the model a Hugging Face repository name means and downloads it into the Hugging Face cache where it is not
/// there, on a thread of its own: with `cachedFirst`, a copy already in the cache is used without asking the Hub;
/// without, the Hub's listing decides. Resolves to the path to open.
///
/// # Errors
///
/// None here: the promise is rejected when the name is not one or the download fails.
#[napi(ts_return_type = "Promise<string>")]
pub fn pull(env: &Env, name: String, cached_first: bool) -> Result<Object<'_>> {
    on_thread(env, move || {
        let Some(hub) = HubRef::parse(&name) else {
            let (status, object) = failure_parts(&Failure::invalid(
                None,
                format!(
                    "{name:?} is not a Hugging Face repository name (org/name, org/name:Q4_K_M, org/name:file.gguf)"
                ),
            ));
            return Err(refused(status, &object));
        };
        let env = Environment::from_process();
        let path = match tenslib::hub::locate(&hub, &env, cached_first).map_err(|e| error(e.to_string()))? {
            Located::Here(path) => path,
            Located::Fetch(plan) => {
                let agent = format!("tenslib-node/{}", env!("CARGO_PKG_VERSION"));
                Hub::with_user_agent(&env, &agent).fetch(&plan, &mut |_| {}).map_err(|e| error(e.to_string()))?
            }
            _ => return Err(error(format!("{name}: found in a way this version does not know"))),
        };
        Ok(path.display().to_string())
    })
}
