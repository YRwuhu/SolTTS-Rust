# SolTTS

<p align="center">
  <img src="images/banner.png" alt="SolTTS" width="640">
</p>

English | [简体中文](README_zh.md)

SolTTS 是一个自托管文本转语音引擎，可原生运行转换后的 GPT-SoVITS v2ProPlus ONNX 模型（无需 Python 运行时）。它作为 .NET 10 实现发布，并集成 Rust 工作区（运行时、HTTP 服务器、CLI、前端、音频支持）。

## 界面

<p align="center">
  <img src="images/webui_dark_theme.png" alt="SolTTS WebUI — 仪表盘（深色主题）" width="720">
</p>

<p align="center">
  <img src="images/synthesis_lab_dark_theme.png" alt="SolTTS WebUI — 合成实验室" width="720">
</p>

<table>
  <tr>
    <td><img src="images/webui_light_theme.png" alt="浅色主题仪表盘" width="360"></td>
    <td><img src="images/voice_manager_dark_theme.png" alt="声音库" width="360"></td>
  </tr>
  <tr>
    <td><img src="images/control_center_dark_theme.png" alt="控制中心" width="360"></td>
    <td><img src="images/model_converter_dark_theme.png" alt="模型转换器" width="360"></td>
  </tr>
</table>

## 能力

- **声音克隆**：基于短参考音频和转写文本进行克隆
- **低延迟流式输出**：通过 HTTP（`audio/pcm`，32 kHz `f32le`）和本地播放实现
- **混合语言 G2P**：支持中英、中日语码转换
- **情感引导**：19 标签控制，支持加权混合（例如 `happy:0.6,shy:0.4`）——参见 [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md)
- **混合 GPU 加速**：通过 onnxruntime-ggml 使用 Vulkan/Metal 声码器，并支持 CPU 回退
- **内置工具**：WebUI、声音管理器、模型转换器、OpenAPI/Scalar 文档

## 快速开始

**Windows**：从 [Releases](https://github.com/YRwuhu/SolTTS/releases) 下载，解压，运行 `.\sol-server.exe`，然后打开 <http://localhost:5000>。

**CLI**：
```bash
sol-cli.exe -O out.wav -- "今天天气真好。"
sol-cli.exe -s -- "今天天气真好。"
sol-cli.exe -e "happy:0.6,shy:0.4" -a 0.35 -O blend.wav -- "能和你一起走真开心。"
```

**HTTP API**（文档位于 `/scalar`）：
```bash
curl -X POST http://localhost:5000/api/tts/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"今天天气真好。","emotionId":"happy","emotionAlpha":0.3}' \
  -o out.wav
```

## 配置

行为由 `config.yaml` 控制（来自 [`config.template.yaml`](config.template.yaml)）。关键选项：`ResourcesDir`、`DefaultAvatarId`、`UseVocoderGgml`、`ParallelSentenceDegree`、`UseEmotionControl`、`G2P.Languages`。

## 从源码构建

需要 `rust-toolchain.toml` 中指定的 nightly 工具链（Rust 1.92+）。`resources/` 下的模型/资源不受 Git 跟踪。

```bash
cargo build --release --workspace
cargo run --release -p soltts-server -- --config config.yaml
dotnet build SolTTS.sln -c Release
```

发布脚本：`./publish.ps1`、`./publish-linux.sh`、`./publish-mac.sh`。

## 仓库布局

```text
SolTTS.Core/   .NET V1 推理引擎、G2P/BERT 前端、情感控制器、SDK
SolTTS.Web/    .NET HTTP 服务器和共享 WebUI 资源
SolTTS.CLI/    .NET CLI 和交互式客户端
crates/        Rust 工作区：契约、前端、音频、运行时、服务器、CLI
native/        可选 Rust 音频原语（sol_audio）
tools/         模型转换、情感提取、基准测试
docs/          技术文档
```

## 文档

- [docs/EMOTION_CONTROL.md](docs/EMOTION_CONTROL.md) — 情感引导与混合
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md) — 基准测试与优化
- [docs/DECODER_BASELINE.md](docs/DECODER_BASELINE.md) — 解码器性能分析与 KV 布局重写
- [docs/GPU_TRACK_PLAN.md](docs/GPU_TRACK_PLAN.md) — GPU 解码器卸载设计

## 许可证与致谢

[MIT 许可证](LICENSE)。原始作品 © 2026 Blackwood416；分支修改 © 2026 YRwuhu。本项为 [AstraTTS](https://github.com/Blackwood416/AstraTTS) 的分支，并借鉴了 [Genie-TTS](https://github.com/High-Logic/Genie-TTS) 和 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)。
