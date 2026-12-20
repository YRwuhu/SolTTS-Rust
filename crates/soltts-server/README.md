# soltts-server

Async Rust HTTP host for the SolTTS HTTP API (`/api/tts/*`) and the existing
WebUI static assets. It is a drop-in backend replacement for `SolTTS.Web`: the
front-end under `SolTTS.Web/wwwroot` is served unchanged from disk.

## Dependencies and integration boundaries

- **`soltts-contract`** — all shared configuration, request/result/audio/emotion
  types, the `TtsEngine` trait, `StreamControl`/`CancellationToken`, and the
  unified `TtsError`.
- **`soltts-audio`** — public `encode_wav` / `encode_samples` APIs are used for
  the full WAV response and raw PCM chunks.
- **Inference runtime** — this crate contains no inference engine. It creates
  and loads engines through the public `EngineFactory` trait:

  ```rust
  #[async_trait]
  pub trait EngineFactory: Send + Sync {
      async fn create(&self, config: &Config) -> Result<Box<dyn TtsEngine>, TtsError>;
  }
  ```

  `build_app(options, config, factory)` / `ServerState::new(...)` accept any
  factory. The `soltts-runtime` crate is currently a placeholder in this
  repository; `main` therefore uses `UnlinkedEngineFactory`, whose engine loads
  successfully (so the WebUI, catalog, filesystem, and converter endpoints stay
  usable) but returns a clear `ModelLoad` error for synthesis and streaming.
  Once `soltts-runtime` exposes its engine, replace `UnlinkedEngineFactory` in
  `src/main.rs` with an adapter that constructs and loads the runtime engine:

  ```rust
  struct RuntimeFactory;
  #[async_trait]
  impl EngineFactory for RuntimeFactory {
      async fn create(&self, config: &Config) -> Result<Box<dyn TtsEngine>, TtsError> {
          // construct soltts-runtime's TtsEngine implementation
      }
  }
  ```

## Startup

```bash
soltts-server --config config.yaml --bind 127.0.0.1:5000
soltts-server -c config.yaml -b 0.0.0.0:5000 --web-root SolTTS.Web/wwwroot --log-format json
```

| Flag | Meaning |
|---|---|
| `-c`, `--config <PATH>` | Config file (`.yaml`/`.yml`/`.json`). Created with defaults if missing. Without it: `./config.yaml`, `./config.json`, then the executable directory. |
| `-b`, `--bind <ADDR>` | Bind address (`host:port`; also accepts `http://+:` / `--urls` forms). Default `127.0.0.1:5000`; env `SOLTTS_BIND`. |
| `--web-root <DIR>` | Static WebUI directory. Default: `./wwwroot`, then `SolTTS.Web/wwwroot` (including parent directories during development). |
| `--log-format <pretty\|json>` | Structured log format. Env `RUST_LOG` / `SOLTTS_LOG_FORMAT`. |

Relative `ResourcesDir` is resolved against the directory containing the loaded
config file (the published layout places `config.yaml` and `resources/` together).
`GET /api/tts/config` returns the configured value as stored in the file.

Logging uses `tracing` with structured fields: startup/config/engine events plus
one log record per HTTP request (`method`, `path`, `status`, `elapsed_ms`).

## Endpoint compatibility

All responses use camelCase JSON (`System.Text.Json` camelCase naming policy).
Request bodies accept camelCase and PascalCase keys case-insensitively (the
WebUI posts a camelCase config snapshot with PascalCase overrides appended).

| Method & route | Status | Notes |
|---|---|---|
| `POST /api/tts/predict` | Compatible | Returns `audio/wav` (IEEE float32 mono for the default format) with `X-Synthesis-Time`, `X-Audio-Duration`, `X-RTF`, `X-Token-Count`. Empty text → `400` `"Text cannot be empty"`; emotion/option validation → `400` `{"error": ...}`. |
| `GET /api/tts/predict-stream` | Compatible | `audio/pcm` `f32le`; headers `X-Audio-Sample-Rate`, `X-Audio-Channels`, `X-Audio-Format`, `Content-Disposition: inline; filename="stream.pcm"`. Repeated `languages` and comma-separated values are accepted. Client disconnect cancels the engine stream. |
| `POST /api/tts/stream/create` | Compatible | Returns `sessionId`, `streamUrl`, `contentType`, `sampleRate`, `channels`, `format`. Sessions are single-use, capped (default 64), and expire via the cleanup loop (completed 5 min, stale 15 min). |
| `GET /api/tts/stream/{sessionId}` | Compatible | Streams PCM with `Content-Disposition: inline; filename="{id}.pcm"`. `404` empty when unknown; `409` if already claimed concurrently. Completion/cancel/disconnect removes the session and cancels inference. |
| `DELETE /api/tts/stream/{sessionId}` | Compatible | `200 {"message":"Session cancelled"}` or `404 {"error":"Session not found"}`; cancels active inference. |
| `GET /api/tts/stream/sessions` | Compatible | camelCase `sessionId`, `text`, `avatarId`, `referenceId`, `speed`, `createdAt`, `isCompleted`, `age`. |
| `GET /api/tts/avatars` | Compatible | `id`, `name`, `description`, `referenceCount`. |
| `GET /api/tts/avatars/{avatarId}` | Compatible | Includes `defaultReferenceId` and references (`id`, `name`, `text`, `language`, `audioPath`); `404 {"error": "Avatar 'x' not found."}`. |
| `GET /api/tts/avatars/{avatarId}/refs` | Compatible | Reference array; same 404 shape. |
| `POST /api/tts/avatars` | Compatible | Upserts an avatar, saves config, reloads engine. Empty id → `400` plain text `"Avatar ID is required."`; success `{"success":true,"message":"Changes saved and reloaded."}`. |
| `DELETE /api/tts/avatars/{id}` | Compatible | Updates `defaultAvatarId` when needed; `404` plain text `Avatar 'x' not found.` |
| `POST /api/tts/avatars/{avatarId}/references` | Compatible | Upserts a reference, saves config, reloads engine. |
| `DELETE /api/tts/avatars/{avatarId}/references/{refId}` | Compatible | Removes a reference; `404` plain text for missing avatar/reference. |
| `POST /api/tts/reload` | Compatible (strict) | Reloads config from disk and rebuilds the engine; `{"success":true,...}` or `500 {"success":false,"message":...}`. Unlike the old loader, malformed YAML/JSON is reported as an error rather than silently replaced with defaults. |
| `GET /api/tts/info` | Compatible | `engine`, `samplingRate`, `device`, `defaultAvatarId`, `avatars`. |
| `GET /api/tts/emotions` | Compatible | `enabled`, `engine`, `baseline`, `maxAlpha`, `defaultAlpha`, and the 19-label list with `readiness`, `usable`, `reason`, `sampleCount`, `consistency`, `defaultAlphaMultiplier`. |
| `GET /api/tts/status` | Compatible | `{"status":"Online","timestamp":...}`. |
| `GET /api/tts/config` | Compatible | Full config in camelCase (`g2P`, `useCoreML`, `coreMLFlags`, ...). |
| `POST /api/tts/config` | Compatible | Accepts camelCase/PascalCase config JSON, validates, saves to the loaded path, reloads engine; `500 {"success":false,"message":...}` on failure. |
| `POST /api/tts/config/reset` | Compatible | Copies `config.template.yaml` from the config directory over the active config and reloads; `404` when the template is missing. |
| `GET /api/tts/fs/avatars` | Compatible | Merged `models_v1` + `avatars` directory list with `hasModel`, `hasAvatar`, `valid`. |
| `GET /api/tts/fs/avatars/{avatarId}/references` | Compatible | Lists `.wav/.mp3/.flac/.ogg` file names; traversal ids are rejected. |
| `GET /api/tts/fs/browse` | Compatible | Desktop/root default, `pattern` wildcard filter, drives, parent, entries with `size` (null for directories). |
| `POST /api/tts/fs/copy-file` | Compatible | Copies into `resources/...` (mapped to configured `ResourcesDir`) or a relative/absolute directory; `400` `"Source file does not exist."` when missing. |
| `POST /api/tts/fs/open-folder` | Compatibility stub | The legacy controller removed this route, but the WebUI still calls it and ignores the response. The Rust server answers `501` JSON and never launches OS processes (headless-safe). |
| `GET /api/tts/converter/status` | Compatible | Detects the external Python environment (`runtime/python.exe` on Windows, `.venv` / `/opt/venv` / `python3` elsewhere), script and templates directory. |
| `GET /api/tts/converter/run` | Compatible | SSE `data: {"type","data"}` stream (`info`/`log`/`warn`/`error`/`success`/`refs_dir`/`done`) from the external Python subprocess `tools/converter/v1_converter.py`; child is killed if the client disconnects. |
| `GET /` and static assets | Compatible | Serves the existing `SolTTS.Web/wwwroot` files (HTML/CSS/JS/images/fonts) via `tower-http` `ServeDir`. |

### Not migrated / intentional differences

| Item | Reason |
|---|---|
| `/openapi/v1.json`, `/scalar` | OpenAPI/Scalar documentation UI is not generated by this server; the WebUI does not call it. |
| `/api/tts/fs/open-folder` OS launch | Intentionally disabled to stay headless/remote-safe; compatibility `501` JSON is returned. |
| Python model converter rewrite | `converter/run` still spawns the external Python `tools/converter/v1_converter.py`; the conversion workflow is **not** Rust-native. |
| Option range validation | `TtsRequest::validate()` / `TtsOptions::validate()` from `soltts-contract` are enforced at the HTTP boundary (`400`), which is stricter than the old controller for out-of-range speed/topK/chunk values. |
| `ResourcesDir` in `GET /api/tts/config` | Returned as stored in the config file rather than auto-combined with the process base directory; relative paths resolve against the config file's directory for all filesystem operations. |
| Config reload parse errors | Reported as `500 {"success":false,...}` instead of silently falling back to defaults. |
| Per-session concurrent `GET /stream/{id}` | A session can be consumed once; a concurrent second request gets `409` instead of starting a duplicate inference. |

## Verification

```bash
cargo fmt --manifest-path crates/soltts-server/Cargo.toml -- --check
cargo check --manifest-path crates/soltts-server/Cargo.toml --all-targets
cargo test --manifest-path crates/soltts-server/Cargo.toml
```

The integration suite (`tests/http_api.rs`) starts a real HTTP listener with a
contract-compliant mock `TtsEngine` and covers WAV synthesis/headers, PCM
streaming, stream sessions and cancellation (including client disconnect and
session removal), emotion/config/avatar/fs/converter endpoints, static WebUI
hosting, and the unlinked-runtime error path.

The crate currently carries its own `[workspace]` table because the repository
root workspace is intentionally untouched. When integrating, add
`"crates/soltts-server"` to the root `members` list and remove the table.
