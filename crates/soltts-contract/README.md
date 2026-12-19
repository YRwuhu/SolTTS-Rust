# soltts-contract

Stable, dependency-light contract shared by all SolTTS Rust crates: serialisable
configuration/request/result/audio/emotion types, the `TtsEngine` trait, and a
unified error type. It preserves the externally observable behavior of the
existing .NET implementation (configuration template, HTTP request fields,
emotion taxonomy, 32 kHz mono `f32le` streaming output).

## Types

| Type | Purpose |
|---|---|
| `Config` | Global configuration; YAML/JSON keys and defaults match `config.template.yaml`. Unknown keys are ignored. Use `Config::from_file/from_yaml_str/from_json_str` to load, `validate()` to check ranges (opt-in), and `resolve_paths(base_dir)` for derived model/dictionary/avatar/emotion vector paths (`ResourcePaths`). |
| `InferenceConfig`, `G2pConfig` | `Inference` and `G2P` sections of `Config`. |
| `Avatar`, `ReferenceAudio` | Voice catalog entries and reference clips. `Avatar::reference()` falls back to the default reference; `ReferenceAudio::resolve_audio_path()` uses the .NET path precedence (absolute, CWD-existing, then `avatars/{id}/references/...`). |
| `TtsRequest` | JSON API payload (`text`, `avatarId`, `referenceId`, `emotionId`, `emotionAlpha`, `speed`, `noiseScale`, `temperature`, `topK`, `streamingChunkSize`, `g2pPriorityMode`, `languages`). Serialises camelCase and also accepts PascalCase aliases. `validate()` checks text/ranges; `to_options(&Config)` merges overrides with config defaults. |
| `TtsOptions` | Concrete inference options matching `TtsOptions.cs` (speed 1.0, noise 0.35, temperature 1.0, top-k 15, streaming chunk size 24, vocoder retrigger 4.0, plus optional overrides). `None` override fields mean "use the active config". |
| `TtsResult` | Full synthesis output: `audio: Vec<f32>`, `token_count`, and `audio_format` (default 32 kHz mono f32le). |
| `AudioFormat`, `SampleFormat` | Explicit sample rate, channel count, and PCM encoding. `AudioFormat::DEFAULT` / `SampleFormat::F32Le` = 32 000 Hz, 1 channel, little-endian f32 raw PCM. |
| `AudioChunk` | One streaming chunk (`samples: Vec<f32>`) in the engine's `AudioFormat`; non-empty chunks concatenate to the full audio. |
| `EmotionInfo`, `EmotionReadiness` | Snapshot entry for one of the 19 emotion labels (`baseline`/`ready`/`experimental`/`unavailable`, optional reason/sample count/consistency/default alpha multiplier). |
| `EmotionId`, `EmotionDefinition`, `ParsedEmotion`, `EmotionComponent` | Canonical 19-label catalog, aliases (Chinese names, English display names, legacy ids), weighted blend parsing, alpha validation (`0..=1.5`), and recommendation presets. |
| `TtsEngine` | Object-safe async engine trait: `load`, `synthesize`, `synthesize_stream`, `emotion_catalog`, `avatar_catalog`, `audio_format`/`sample_rate`. |
| `StreamControl`, `AudioStream`, `CancellationToken` | Streaming cancellation and backpressure controls, and the boxed `Stream<Item = Result<AudioChunk, TtsError>>` returned by `synthesize_stream`. |
| `TtsError`, `TtsErrorKind`, `ErrorEnvelope` | Unified error type, coarse kind enum, and serialisable error envelope. |

## Engine trait contract

- `TtsEngine: Send + Sync` and object-safe (`Arc<dyn TtsEngine>` / `Box<dyn TtsEngine>`).
- `load(&mut self, &Config)` is the async initialization step; it loads models/resources and returns `ModelLoad` / `ResourceMissing` / `Io` errors on failure.
- `synthesize(text, options)` is full-sentence synthesis; returns `Validation` for empty text/bad options and `Inference` for generation failures.
- `synthesize_stream(text, options, StreamControl)` returns a **pull-based** stream:
  - **Backpressure**: generate only when polled; never buffer more than `StreamControl::max_buffered_chunks` chunks ahead of the consumer. Producers using channels must use a bounded channel and await sends.
  - **Cancellation**: observe `StreamControl::cancellation` between token/chunk steps and while waiting to send. On cancellation, stop promptly, release sessions/leases, yield a final `Err(TtsError::Cancelled)`, then end the stream. Dropping the stream also cancels internal work.
  - **Format**: every `AudioChunk` is non-empty and in `audio_format()`; chunks are in generation order.
- `emotion_catalog()` returns `None` when emotion control is disabled/unsupported, otherwise a 19-label snapshot.
- `avatar_catalog()` returns the configured voice catalog snapshot.

## Error conventions

`TtsError` variants map to `TtsErrorKind`:

| Variant | Kind | Meaning |
|---|---|---|
| `Config(String)` | `config` | Config parse/serialization or config validation failure |
| `ResourceMissing { resource, path }` | `resource_missing` | Required model/dictionary/reference/vector/avatar file is missing |
| `ModelLoad { model, message }` | `model_load` | Model exists but failed to load/initialize (ONNX session, plugin EP, ...) |
| `Validation(String)` | `validation` | Invalid input: empty text, unknown emotion, alpha/speed/etc. out of range |
| `Inference(String)` | `inference` | Synthesis/generation failure |
| `Io { path, source }` | `io` | Filesystem/OS I/O failure |
| `Cancelled` | `cancelled` | Operation cancelled via token or dropped stream |

Callers should branch on `TtsError::kind()` / `is_cancelled()` rather than
matching message text. `to_envelope()` produces `{ "kind", "message" }` for JSON
error responses. Constructors (`TtsError::config`, `resource_missing`,
`model_load`, `validation`, `inference`, `io_at`) keep error creation concise.

## Serialization notes

- `Config`, `Avatar`, `ReferenceAudio` use PascalCase keys to match
  `config.template.yaml` / `config.template.json`.
- `TtsRequest`, `TtsOptions`, `TtsResult`, `AudioFormat`, `EmotionInfo` use
  camelCase JSON keys to match the existing HTTP API; `TtsRequest` also accepts
  PascalCase aliases.
- `SampleFormat` serialises as `"f32le"` / `"i16le"`; `EmotionReadiness` as
  `"baseline"` / `"ready"` / `"experimental"` / `"unavailable"`.
