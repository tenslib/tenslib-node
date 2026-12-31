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
//!   this module           Model (a Backend), ChatStream (a thread and a queue), Server, Download; each slow call on
//!                         a thread of its own, settling a promise, so that the event loop is never held
//!     v
//!   tensserve::Engine     a tenslib Session: chat, embeddings, reranking
//!   tensserve::EmbeddingEngine  a tenslib Encoder (BERT-style models): embeddings, reranking
//!   tensserve::Server     the same engine over HTTP, on threads of its own (Model.serve)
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
use std::thread::JoinHandle;

use napi::bindgen_prelude::*;
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi::{Env, JsDeferred, Status};
use napi_derive::napi;
use serde::Deserialize;
use serde_json::{Value, json};
use tenslib::hub::{Environment, Hub, HubRef, Located, Progress};
use tenslib::session::{DeviceChoice, DraftOptions, ExpertStore, LOOKUP_TOKENS, Session, SessionOptions};
use tensserve::tensapi::chat::ChatRequest;
use tensserve::tensapi::embeddings::EmbeddingRequest;
use tensserve::tensapi::rerank::RerankRequest;
use tensserve::{Backend, EmbeddingEngine, Engine, Failure, Listener, Piece};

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
    projector: Option<String>,
    draft: Option<String>,
    draft_max: Option<u32>,
    /// `tenslib.js` makes `true` a number.
    mtp: Option<u32>,
    /// `tenslib.js` leaves "auto" out, and makes "off" 0.
    expert_store: Option<f64>,
    prompt_cache_gb: Option<f64>,
}

/// `gib` GiB in bytes, or what is wrong with it as an amount for the option `name`.
fn bytes(name: &str, gib: f64) -> std::result::Result<u64, String> {
    if gib.is_finite() && gib >= 0.0 {
        Ok((gib * f64::from(1u32 << 30)) as u64)
    } else {
        Err(format!("{name} {gib} is not an amount of memory"))
    }
}

/// How a model is run, checked.
struct Opening {
    device: DeviceChoice,
    mode: String,
    context: Option<usize>,
    gpu_weight_bytes: Option<u64>,
    chat_template: Option<String>,
    thinking: Option<bool>,
    /// The model's projector file (its vision tower), for requests with pictures.
    projector: Option<PathBuf>,
    /// A model that proposes tokens, and the most it proposes at a time.
    draft: Option<(PathBuf, usize)>,
    /// The most tokens the model's own MTP block proposes at a time.
    mtp: Option<usize>,
    expert_store: ExpertStore,
    /// The memory for the keys and values of conversations the model moved on from.
    prompt_cache_bytes: usize,
}

impl Opening {
    fn read(options: &str) -> std::result::Result<Self, String> {
        let options: Options =
            serde_json::from_str(options).map_err(|e| format!("Model.open's options could not be read: {e}"))?;
        let device = match options.device.as_deref().unwrap_or("auto") {
            "auto" => DeviceChoice::Auto,
            "cpu" => DeviceChoice::Cpu,
            "cuda" => DeviceChoice::Cuda(0),
            "metal" => DeviceChoice::Metal,
            name => name
                .strip_prefix("cuda:")
                .and_then(|n| n.parse().ok())
                .map(DeviceChoice::Cuda)
                .ok_or_else(|| format!("device {name:?}: auto, cpu, cuda, cuda:N or metal"))?,
        };
        let gpu_weight_bytes = options.gpu_memory_gb.map(|n| bytes("gpuMemoryGb", n)).transpose()?;
        let expert_store = match options.expert_store.map(|n| bytes("expertStore", n)).transpose()? {
            None => ExpertStore::Auto,
            Some(0) => ExpertStore::Off,
            Some(bytes) => ExpertStore::Bytes(bytes),
        };
        if options.draft_max == Some(0) || options.mtp == Some(0) {
            return Err("draftMax and mtp: at least one token at a time".to_string());
        }
        for (name, file) in [("projector", &options.projector), ("draft", &options.draft)] {
            if let Some(file) = file.as_ref().filter(|f| !Path::new(f).exists()) {
                return Err(format!("{name} {file}: no such file or directory"));
            }
        }
        let draft_max = options.draft_max.map_or(tenslib::session::DRAFT_TOKENS, |n| n as usize);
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
            projector: options.projector.map(PathBuf::from),
            draft: options.draft.map(|path| (PathBuf::from(path), draft_max)),
            mtp: options.mtp.map(|n| n as usize),
            expert_store,
            prompt_cache_bytes: bytes("promptCacheGb", options.prompt_cache_gb.unwrap_or(0.0))? as usize,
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
        // where it cannot). The replies are the model's own either way. A draft model or the MTP block proposes where
        // it is asked for, in place of prompt lookup.
        lookup: (how.draft.is_none() && how.mtp.is_none()).then_some(LOOKUP_TOKENS),
        draft: how.draft.clone().map(|(path, max_tokens)| DraftOptions { path, parts: Vec::new(), max_tokens }),
        mtp: how.mtp,
        projector: how.projector.clone(),
        expert_store: how.expert_store,
        prompt_cache_bytes: how.prompt_cache_bytes,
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
    /// None once closed. (JavaScript frees an object when it likes, and a model's memory cannot wait for that: `close`.)
    backend: Arc<Mutex<Option<Arc<dyn Backend>>>>,
    id: String,
    path: PathBuf,
    about: About,
}

impl Model {
    /// The model's engine, or the error of a model that was closed.
    fn backend(&self) -> Result<Arc<dyn Backend>> {
        let backend = self.backend.lock().unwrap_or_else(|e| e.into_inner()).clone();
        backend.ok_or_else(|| error("the model is closed"))
    }
}

#[napi]
impl Model {
    /// Opens the model at `path` (a GGUF file, the first part of a split one, or a Hugging Face model directory) as
    /// `id`, with `options` as JSON (`Options`, by their camelCase names), on a thread of its own.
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
            Ok(Model { backend: Arc::new(Mutex::new(Some(backend))), id, path, about })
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
        let backend = self.backend()?;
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
        let backend = self.backend()?;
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
        let backend = self.backend()?;
        on_thread(env, move || match backend.rerank(&request) {
            Ok(answer) => serde_json::to_string(&answer).map_err(|e| error(e.to_string())),
            Err(failure) => {
                let (status, object) = failure_parts(&failure);
                Err(refused(status, &object))
            }
        })
    }

    /// Serves the model at `address` (`127.0.0.1:8080`; port 0 takes a free one) on threads of its own, until closed.
    ///
    /// # Errors
    ///
    /// The address cannot be listened on (a port in use, say).
    #[napi]
    pub fn serve(&self, address: String, api_key: Option<String>, chat_page: bool) -> Result<Server> {
        let listener = Listener::tcp(&address).map_err(|e| error(format!("cannot listen on {address}: {e}")))?;
        let mut options = tensserve::Options::default()
            .with_server(concat!("tenslib-node/", env!("CARGO_PKG_VERSION")))
            .with_chat_page(chat_page);
        options.api_key = api_key;
        let address = listener.address();
        let server = tensserve::Server::new(self.backend()?, options);
        let stop = server.stopper();
        let thread = std::thread::Builder::new()
            .name("tenslib-serve".to_string())
            .spawn(move || {
                let _ = server.serve(listener);
            })
            .map_err(|e| error(format!("cannot start the server's thread: {e}")))?;
        Ok(Server { address, stop, thread: Arc::new(Mutex::new(Some(thread))) })
    }

    /// What the model is, as JSON text: the engine's description, and `id`, `path`, `kind` (`chat` or
    /// `embedding`), `device` and `warnings`.
    ///
    /// # Errors
    ///
    /// The model is closed.
    #[napi]
    pub fn info(&self) -> Result<String> {
        let mut info = self.backend()?.info();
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
        Ok(info.to_string())
    }

    /// Closes the model and frees its memory, on a thread of its own: at once, or when the replies under way and the
    /// servers that use it have ended.
    ///
    /// # Errors
    ///
    /// A thread that cannot be started.
    #[napi(ts_return_type = "Promise<void>")]
    pub fn close<'env>(&self, env: &'env Env) -> Result<Object<'env>> {
        let backend = Arc::clone(&self.backend);
        on_thread(env, move || {
            let backend = backend.lock().unwrap_or_else(|e| e.into_inner()).take();
            drop(backend);
            Ok(())
        })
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

/// A model served over HTTP from this process (`Model.serve`): tensserve's server, the one behind `tensrun serve`, on
/// threads of its own. It answers from the same engine as `Model.chat`, so requests from both take turns.
#[napi]
pub struct Server {
    address: String,
    stop: Arc<AtomicBool>,
    thread: Arc<Mutex<Option<JoinHandle<()>>>>,
}

#[napi]
impl Server {
    /// Where it listens: `http://127.0.0.1:8080`.
    #[napi(getter)]
    pub fn address(&self) -> String {
        self.address.clone()
    }

    /// Stops the server; the promise is settled when it has ended and its port is free. A reply under way ends at its
    /// next token.
    ///
    /// # Errors
    ///
    /// A thread that cannot be started.
    #[napi(ts_return_type = "Promise<void>")]
    pub fn close<'env>(&self, env: &'env Env) -> Result<Object<'env>> {
        self.stop.store(true, Ordering::Relaxed);
        let thread = Arc::clone(&self.thread);
        on_thread(env, move || {
            // Held while joining, so that a second close waits for the same end.
            let mut thread = thread.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(thread) = thread.take() {
                let _ = thread.join();
            }
            Ok(())
        })
    }
}

/// A function of JavaScript's that any thread may call with a text, without waiting for it.
type Tell = ThreadsafeFunction<String, (), String, Status, false>;

/// A download from the Hugging Face Hub, which can be stopped.
#[napi]
#[derive(Default)]
pub struct Download {
    stop: Arc<AtomicBool>,
}

#[napi]
impl Download {
    /// A download that has not begun.
    #[napi(constructor)]
    pub fn new() -> Self {
        Download::default()
    }

    /// Stops the download: its promise is rejected within a mebibyte. What arrived stays in the cache, and the next one
    /// goes on from there.
    #[napi]
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Finds the model a Hugging Face repository name means and downloads it into the Hugging Face cache where it is not
    /// there, on a thread of its own: with `cachedFirst`, a copy already in the cache is used without asking the Hub;
    /// without, the Hub's listing decides. Resolves to the path to open. `progress` is called with each event as JSON
    /// text: `{"event": "have" | "receiving" | "received", "file": ..., "done": ..., "total": ...}`.
    ///
    /// # Errors
    ///
    /// None here: the promise is rejected when the name is not one or the download fails.
    #[napi(ts_return_type = "Promise<string>")]
    pub fn run<'env>(
        &self,
        env: &'env Env,
        name: String,
        cached_first: bool,
        progress: Option<Tell>,
    ) -> Result<Object<'env>> {
        let stop = Arc::clone(&self.stop);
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
                    let agent = concat!("tenslib-node/", env!("CARGO_PKG_VERSION"));
                    let mut report = |p: Progress<'_>| {
                        let Some(tell) = &progress else { return };
                        let event = match p {
                            Progress::Have { file } => json!({"event": "have", "file": file}),
                            Progress::Receiving { file, done, total } => {
                                json!({"event": "receiving", "file": file, "done": done, "total": total})
                            }
                            Progress::Received { file } => json!({"event": "received", "file": file}),
                            _ => return,
                        };
                        tell.call(event.to_string(), ThreadsafeFunctionCallMode::NonBlocking);
                    };
                    Hub::with_user_agent(&env, agent)
                        .stop_when(stop)
                        .fetch(&plan, &mut report)
                        .map_err(|e| error(e.to_string()))?
                }
                _ => return Err(error(format!("{name}: found in a way this version does not know"))),
            };
            Ok(path.display().to_string())
        })
    }
}
