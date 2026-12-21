# SolTTS

<p align="center">
  <img src="images/banner.png" alt="SolTTS" width="640">
</p>

English | [简体中文](README_zh.md)

SolTTS is a self-hosted text-to-speech engine that runs converted GPT-SoVITS v2ProPlus ONNX models natively (no Python runtime). It ships as a .NET 10 implementation with an integrated Rust workspace (runtime, HTTP server, CLI, frontend, audio support).

## Interface

<p align="center">
  <img src="images/webui_dark_theme.png" alt="SolTTS WebUI — Dashboard (dark)" width="720">
</p>

<p align="center">
  <img src="images/synthesis_lab_dark_theme.png" alt="SolTTS WebUI — Synthesis Lab" width="720">
</p>

<table>
  <tr>
    <td><img src="images/webui_light_theme.png" alt="Light theme dashboard" width="360"></td>
    <td><img src="images/voice_manager_dark_theme.png" alt="Voice Library" width="360"></td>
  </tr>
  <tr>
    <td><img src="images/control_center_dark_theme.png" alt="Control Center" width="360"></td>
    <td><img src="images/model_converter_dark_theme.png" alt="Model Converter" width="360"></td>
  </tr>
</table>

## Capabilities

- **Voice cloning** from a short reference clip and transcript
- **Low-latency streaming** via HTTP (`audio/pcm`, 32 kHz `f32le`) and local playback
- **Mixed-language G2P**: Chinese/English and Chinese/Japanese code-switching
- **Emotion guidance**: 19-label control with weighted blends (e.g. `happy:0.6,shy:0.4`) — see [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md)
- **Hybrid GPU acceleration**: Vulkan/Metal vocoder via onnxruntime-ggml with CPU fallback
- **Built-in tooling**: WebUI, voice manager, model converter, OpenAPI/Scalar docs

> V1 (ONNX) inference only; legacy V2 markers are ignored.

## Quick Start

**Windows**: download from [Releases](https://github.com/YRwuhu/SolTTS/releases), extract, run `.\sol-server.exe`, then open <http://localhost:5000>.

**CLI**:
```bash
sol-cli.exe -O out.wav -- "今天天气真好。"
sol-cli.exe -s -- "今天天气真好。"
sol-cli.exe -e "happy:0.6,shy:0.4" -a 0.35 -O blend.wav -- "能和你一起走真开心。"
```

**HTTP API** (docs at `/scalar`):
```bash
curl -X POST http://localhost:5000/api/tts/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"今天天气真好。","emotionId":"happy","emotionAlpha":0.3}' \
  -o out.wav
```

## Configuration

Behavior is controlled by `config.yaml` (from [`config.template.yaml`](config.template.yaml)). Key options: `ResourcesDir`, `DefaultAvatarId`, `UseVocoderGgml`, `ParallelSentenceDegree`, `UseEmotionControl`, `G2P.Languages`.

## Building from Source

Requires the nightly toolchain in `rust-toolchain.toml` (Rust 1.92+). Models/resources under `resources/` are not tracked in Git.

```bash
cargo build --release --workspace
cargo run --release -p soltts-server -- --config config.yaml
dotnet build SolTTS.sln -c Release
```

Publish scripts: `./publish.ps1`, `./publish-linux.sh`, `./publish-mac.sh`.

## Repository Layout

```text
SolTTS.Core/   .NET V1 inference engine, G2P/BERT frontend, emotion controller, SDK
SolTTS.Web/    .NET HTTP server and shared WebUI assets
SolTTS.CLI/    .NET CLI and interactive client
crates/        Rust workspace: contracts, frontend, audio, runtime, server, CLI
native/        Optional Rust audio primitives (sol_audio)
tools/         Model conversion, emotion extraction, benchmarks
docs/          Technical documentation
```

## Documentation

- [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md) — Emotion guidance and blending
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md) — Benchmarks and optimizations
- [docs/DECODER_BASELINE.md](docs/DECODER_BASELINE.md) — Decoder profiling and KV-layout rewrite
- [docs/GPU_TRACK_PLAN.md](docs/GPU_TRACK_PLAN.md) — GPU decoder offload design

## License & Acknowledgements

[MIT License](LICENSE). Original work © 2026 Blackwood416; fork modifications © 2026 YRwuhu. Fork of [AstraTTS](https://github.com/Blackwood416/AstraTTS), drawing on [Genie-TTS](https://github.com/High-Logic/Genie-TTS) and [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS).
