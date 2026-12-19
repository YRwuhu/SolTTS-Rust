# SolTTS Rust 重构：构建与迁移状态

本文档说明 SolTTS 从 .NET 10 实现向 Rust workspace 迁移时的 crate 划分、构建方式、运行配置、资源目录布局、尚未迁移的 Python 工具，以及平台差异。**它是迁移状态记录，不是“全部完成”的声明**：以下“已完成 / 部分完成 / 未迁移”均以仓库当前代码为准。

## 1. Crate 划分

| Crate | 路径 | 职责 | 当前状态 |
|---|---|---|---|
| `soltts-contract` | `crates/soltts-contract/` | 全 workspace 共享的公共契约：`Config`、`Avatar`、`TtsRequest`/`TtsOptions`/`TtsResult`、`AudioFormat`/`AudioChunk`、19 类情绪目录与混合解析、`TtsEngine` trait、`TtsError`/`TtsErrorKind`/`ErrorEnvelope`、`StreamControl`/`CancellationToken`。 | 已完成并带契约测试（配置模板解析、请求校验、情绪别名/混合、错误映射、流式 control 等）。 |
| `soltts-runtime` | `crates/soltts-runtime/` | V1 ONNX 推理运行时：模型加载与元数据校验、参考音频处理、T2S 编码/自回归解码、VITS 声码器、整句与流式合成、情绪 τ 注入与混合、文本前端适配、音色/参考切换、GPU provider 回退诊断。实现 `soltts_contract::TtsEngine`。 | **迁移中**：crate 骨架与部分模块正在落地（`Cargo.toml` 声明 `ort` 动态加载、`ggml`/`coreml`/`directml` feature），推理/引擎公共入口（`V1TtsEngine`）及其验证以该 crate 最终代码和 README 为准。本仓库同时存在未迁移的 .NET 推理实现（`SolTTS.Core/Core/InferenceEngineV1.cs`、`TtsEngineV1.cs`、`TtsEnginePool.cs`）；不得声称 Rust 运行时已完成或与 .NET 逐项等价。 |
| `soltts-frontend` | `crates/soltts-frontend/` | 文本规范化、中/英/日/混读 G2P（Jieba、OpenJTalk、CMU 词典、神经 G2P 等）、BERT/Roberta tokenizer 与特征提取。 | 已提交实现（含 G2P/符号表/文本规范化/BERT tokenizer 与测试）；runtime 是否已完全接入其公共特征接口以 runtime 代码为准，未接入部分由 runtime 内部适配层承担。 |
| `soltts-audio` | `crates/soltts-audio/` | WAV 读写（PCM8/16/24/32 与 float32/64，支持 `WAVE_FORMAT_EXTENSIBLE`）、采样格式转换、单声道/多声道处理、`f32le`/`i16le` 编码、流式可取消写入、DSP（高通滤波、crossfade/fade、重采样、`AudioPipeline`）、SPSC ring buffer、实时播放抽象（`AudioPlayer`/`NullPlayer`/`MemoryPlayer`，可选 `cpal-backend`/`wasapi` feature）。 | 已实现并带测试（crate 文件在树中，尚未加入根 workspace）；设备播放后端是可选 feature，默认不编译，非 Windows 构建不会因它失败。 |
| `soltts-cli` | `crates/soltts-cli/` | 兼容旧 `SolTTS.CLI/Program.cs` 的命令行客户端：参数解析、配置发现与覆盖、单次合成写 WAV/PCM、流式播放并保存、交互模式、Ctrl+C 取消、退出码与诊断。仅使用 `soltts-contract`、`soltts-runtime` 与 `soltts-audio` 的公共接口。 | 本次完成（详见下文兼容表）。依赖 `soltts-runtime` 公共引擎。 |
| `soltts-server` | `crates/soltts-server/` | 兼容现有 `/api/tts` HTTP API 与 WebUI 静态资源托管的异步服务。 | 迁移中（当前未链接推理运行时，默认工厂会在合成请求上返回明确错误直到注入 runtime 引擎）；WebUI 前端文件仍复用 `SolTTS.Web/wwwroot`，模型转换等端点是否已迁移以其代码/报告为准。 |

旧的 .NET 工程（`SolTTS.Core`、`SolTTS.CLI`、`SolTTS.Web`、`SolTTS.Tests`）仍在仓库中，是当前可运行的参考实现；在 Rust 侧未逐项验证前，不应删除或替换旧工程。

### 关于 workspace 成员

仓库根 `Cargo.toml` 当前只声明了 `crates/soltts-contract` 为 workspace member（且明确排除了 `native/sol_audio`）。各新 crate 在迁移期间可能自带 `[workspace]` 表以便独立开发和测试。整合时应由维护者把需要的 crate 加入根 `Cargo.toml` 的 `members` 并移除子 crate 中的 `[workspace]` 表；本 CLI crate 不修改根 manifest。

## 2. 构建命令

工具链由根 `rust-toolchain.toml` 固定为 nightly，组件包含 `rustfmt` 与 `clippy`。首次构建需要可用的 crates 缓存或网络（`soltts-audio` 的 `cpal` 为可选依赖；`soltts-runtime` 的依赖以该 crate 的 manifest 为准）。

当前仓库根 `Cargo.toml` 的 `members` 只包含 `crates/soltts-contract`，而各迁移中的 crate（`soltts-audio`、`soltts-runtime`、`soltts-frontend`、`soltts-cli`、`soltts-server`）各自带有独立 `[workspace]` 表。因此：

- 在根目录直接执行 `cargo check --workspace` 只会检查 `soltts-contract`；要检查全部 crate，需要维护者先把它们加入根 `members` 并删除子 crate 的 `[workspace]` 表（或使用一个显式列出所有成员的临时/整合 workspace）。
- 集成后的标准命令：

```bash
cargo check --workspace --all-targets
cargo test --workspace
cargo build --release -p soltts-cli
```

- 在当前迁移状态下，`soltts-cli` 可在列出 `soltts-contract`、`soltts-audio`、`soltts-runtime`、`soltts-cli` 的隔离 workspace 中验证：

```bash
cargo fmt -p soltts-cli -- --check
cargo check -p soltts-cli
cargo test -p soltts-cli
cargo clippy -p soltts-cli --all-targets -- -D warnings

# 启用本地设备播放后端（CPAL：Windows WASAPI 共享模式 / macOS CoreAudio / Linux ALSA）
cargo build --release -p soltts-cli --features playback
```

注意：`soltts-runtime` 的 `rust-version = "1.92"` 高于根 `[workspace.package]` 的 `rust-version = "1.85"`，且使用 `ort` 等较重依赖；整合时需统一工具链/版本约束并由维护者确认。

`soltts-cli` 当前使用 `rust-version = "1.85"`、edition 2021，依赖 `soltts-contract`、`soltts-audio`、`soltts-runtime`、`futures-core`、`tokio`（rt-multi-thread/macros/io-std/io-util/sync/time）、`chrono`。

`soltts-cli` 的 feature：

| Feature | 作用 |
|---|---|
| `default`（空） | 不编译设备播放后端；`-s` 与 `--play` 仍会合成并写 WAV/PCM，只给出“播放不可用”的清晰诊断。 |
| `playback` | 打开 `soltts-audio/cpal-backend`，启用 CPAL 设备输出。 |

其他 crate 的独立构建方式见各自 `Cargo.toml` 与 `README.md`。`native/sol_audio` 是独立的 cdylib，不属于根 workspace，构建命令为 `cd native/sol_audio && cargo build --release`（见 `native/sol_audio/README.md`）。

## 3. 运行配置

### 配置文件发现顺序

`soltts-cli` 与旧 CLI 对齐：

1. `-c/--config <path>` 指定路径；不存在时创建一份默认 `Config`（等价 `TTSConfig.LoadOrCreate`）。
2. 当前目录的 `config.yaml`，然后 `config.json`。
3. 可执行文件所在目录的 `config.yaml`，然后 `config.json`。
4. 都没有时使用内置默认配置并给出提示。

`soltts-cli -c` 会对加载后的配置执行 `Config::validate()`；非法取值以退出码 2 和类别化诊断报告。旧的 .NET `TTSConfig.Load` 在解析失败时会回退默认值，Rust 默认不静默回退（避免带着错误配置运行）。

文件格式按扩展名区分：`.yaml`/`.yml` 用 YAML（PascalCase 键，未知键忽略，与 `config.template.yaml` 一致），其余按 JSON（`config.template.json` 兼容旧键，如 `RefAudioPath`/`RefText` 被忽略，未识别字段不报错）。

### 配置项

完整参考见根目录 `config.template.yaml`；`soltts-contract` 的 `Config` 字段与模板一一对应，包括：

- 资源与音色：`ResourcesDir`、`DefaultAvatarId`、`Avatars`（`References` 含 `AudioPath`/`Text`/`Language`）。
- ONNX Runtime：`IntraOpNumThreads`、`InterOpNumThreads`、`GraphOptimizationLevel`、`IntraOpAllowSpinning`、`ParallelExecution`、`ParallelSentenceDegree`。
- 加速与模型变体：`UseVocoderGgml`、`UseBertCache`、`UseBertNoLoopModel`、`UseBertGgml`、`UseStageDecoderLoopModel`、`UseFusedQkvDecoder`、`UseNativeKvLayout`、`UseCoreML`、`CoreMLFlags`（macOS CoreML 等可选能力取决于 runtime crate 的实际实现与 feature，不应假定默认可用）。
- 情绪：`UseEmotionControl`、`EmotionVectorPath`、`EmotionAlpha`（0–1.5）、`UseEmotionProsodyPresets`。
- 会话池与合成：`PoolCapacity`、`ReuseMemory`、`Speed`、`NoiseScale`、`Temperature`、`TopK`、`StreamingMode`、`StreamingChunkSize`、`StreamingPreBufferChunks`、`VocoderRetriggerFactor`。
- 旧 CLI 音频字段：`WasapiExclusiveMode`、`LockFreeBufferSize`、`UseNativeAudio`（.NET 专用开关；Rust CLI 使用 `soltts-audio`，不加载 `sol_audio.dll`）。
- 其他：`DebugMode`、`Inference.*`（重试与长度阈值）、`G2P.*`（`CustomDictPath`、`PriorityMode`、`Languages`）。

CLI 级覆盖：`--debug` 强制 `DebugMode=true`；`-L/--langs` 覆盖 `G2P.Languages`；`-p/--priority`、`-e/--emotion`、`-a/--emotion-alpha` 通过 `TtsRequest` 合并进 `TtsOptions`，不写回配置。

### 资源目录布局

资源根目录为 `ResourcesDir`（默认 `./resources`，相对于调用方基准目录）。契约规定基准目录由宿主提供，`Config::resolve_paths(base_dir)` 负责拼接；`soltts-cli` 只把 `Config` 传给 `TtsEngine::load`，相对路径的实际解析以 `soltts-runtime` 的实现约定为准。`Config::resolve_paths` 派生的布局：

```text
resources/
├── models_v1/
│   └── <avatar_id>/
│       ├── t2s_encoder.onnx
│       ├── t2s_first_stage_decoder.onnx
│       ├── t2s_stage_decoder.onnx
│       ├── prompt_encoder.onnx
│       ├── vits.onnx
│       ├── t2s_first_stage_decoder_kvlayout.onnx   # 可选，UseNativeKvLayout
│       ├── t2s_stage_decoder_kvlayout.onnx         # 可选
│       ├── t2s_stage_decoder_loop.onnx             # 可选，UseStageDecoderLoopModel
│       └── t2s_stage_decoder_qkv.onnx              # 可选，UseFusedQkvDecoder
├── avatars/
│   └── <avatar_id>/references/*.wav                # 参考音频
├── shared/
│   ├── custom_dict.txt                             # G2P.CustomDictPath（默认）
│   ├── g2p/
│   │   ├── dicts/chinese/{mandarin_pinyin.dict,opencpop-strict.txt,polyphonic.json,jieba/}
│   │   ├── dicts/english/{cmudict.dict,en_special_words.txt}
│   │   ├── dicts/japanese/open_jtalk_dic_utf_8-1.11/
│   │   └── models/{checkpoint20.npz,english/taggers/...,english/wordsegment/...}
│   └── v1_extra/
│       ├── bert/roberta.onnx (+ tokenizer/{tokenizer.json,vocab.txt,...})
│       ├── hubert/chinese-hubert-base_full.onnx
│       └── speaker_encoder.onnx
└── emotion_vectors/
    ├── manifest.json                               # format: soltts-emotion-tau, version 2
    └── tau_<emotion>.f32                           # 18 个非基线情绪向量
```

`config.template.yaml` 中 `EmotionVectorPath` 为相对 `ResourcesDir` 的路径；若 `ResourcesDir/EmotionVectorPath` 不存在，`Config::effective_emotion_vector_path` 会回退到基准目录下的同名目录（对应 .NET 输出目录回退）。`UseBertNoLoopModel=true` 时优先使用 `bert/roberta_noloop.onnx`（存在时）。仓库的 `resources/` 不应假定包含全部模型权重；权重通常不在 Git 中。

## 4. CLI 参数与行为兼容性

`soltts-cli` 可执行文件名为 `sol-cli`（与旧 `SolTTS.CLI.csproj` 的 `AssemblyName` 一致）。

| 旧参数 | Rust 参数 | 兼容行为 |
|---|---|---|
| `-c`, `--config <path>` | 同左 | 支持 `--config=path`；缺值报错退出 2；文件缺失时创建默认配置并提示。 |
| `-o`, `-O`, `--output <path>` | 同左 | 保留“目录/无扩展名视为目录并追加 `{avatar}_{yyyyMMdd_HHmmss}.wav`”规则；去引号；支持 `=value`。Rust 新增：`-o -` 输出裸 `f32le` PCM 到 stdout（诊断走 stderr）；扩展名 `.pcm` 写裸 PCM。 |
| `-s`, `--stream` | 同左 | 启用流式合成+播放（同时累积并保存输出）；未指定 `-s` 时跟随 `StreamingMode` 配置。播放后端不可用时仍完成合成与文件保存并警告。 |
| `-p`, `--priority <0\|1\|2>` | 同左 | 非数字或越界报错退出 2（旧版会静默忽略非法值）；作用于单次请求的 G2P 优先级。 |
| `-L`, `--langs <l1[,l2]>` | 同左 | 逗号分隔，校验为 `zh`/`en`/`ja` 且最多两个。 |
| `--debug` | 同左 | 强制 `DebugMode=true`，并打印配置摘要。 |
| `-e`, `--emotion <name>` | 同左 | 接受英文 ID、中文名、别名、加权混合（如 `happy:0.6,shy:0.4`）；`calm`/`none`/`off` 等基线不注入；未知标签报错并列出 19 类标签。 |
| `-a`, `--emotion-alpha <f>` | 同左 | 解析并校验 `0..=1.5`；非数字/越界报错退出 2（旧版部分非法值被静默忽略）。 |
| `-h`, `--help`, `/?` | 同左 | 打印帮助并退出 0。 |
| `--` | 同左 | 其后全部作为文本。 |
| 位置参数文本 | 同左 | 以空格连接；不传文本进入交互模式。 |
| （无） | `--pcm` | 新增：WAV 输出也可以 `--pcm`/`.pcm` 形式写裸 `f32le`。 |
| （无） | `--play` | 新增：非流式合成后尝试通过本地设备播放；不可用/失败只警告，不阻止写文件。 |

未知 flag 或缺失参数：打印 `[Error] ...` 与用法提示，退出码 2。

交互命令：`/avatar <id>`、`/avatars`、`/ref <id>`、`/refs`、`/stream`、`/output <path|off|clear>`、`/priority <0|1|2|default>`、`/langs <l1[,l2]>`、`/emotion <name|blend|off> [alpha]`、`/reload`、`/help`、`/exit`（新增 `/quit`）；支持旧 CLI 的唯一前缀模糊匹配与歧义提示。

退出码：`0` 成功；`1` 引擎/模型/资源/推理/I/O 错误；`2` 用法/配置/输入校验错误；`130` 用户取消（Ctrl+C，Unix 惯例）。

取消与 Unicode：

- Windows 控制台调用 `SetConsoleOutputCP`/`SetConsoleCP(65001)`；Unix 使用终端当前 locale。源码与文件 I/O 均为 UTF-8，中文/日文文本可直接作为参数、交互输入和输出路径。
- Ctrl+C 通过平台处理器设置原子标志并取消当前 `CancellationToken`：整句合成在 await 点取消；流式合成在拉取/推送到播放器时取消，已生成音频会尽量保存后以 130 退出；交互空闲时 Ctrl+C 结束进程。
- 所有状态/错误文本通过 stderr 或 stdout 输出，`-o -` 时 stdout 仅含 PCM 字节。

## 5. 尚未迁移的 Python 转换器与工具

以下仍为 Python（或 .NET 工具），不属于 Rust CLI，也不由 `soltts-cli` 调用：

- 模型转换器：`tools/converter/v1_converter.py`（GPT-SoVITS v2ProPlus → ONNX；依赖 PyTorch/onnx/onnxruntime，虚拟环境由 `init-env.sh`/`init-env-mac.sh` 创建于 `tools/converter/.venv`，模板在 `tools/converter/templates/`）。
- 图重写/优化脚本：`drop_noop_layout.py`、`export_decoder_body.py`、`export_multiposition.py`、`export_multiposition_body.py`、`fuse_kv_layout.py`、`fuse_qkv_split.py`、`fuse_qlinearmatmul.py`、`rewrite_argmax_as_topk.py`、`roberta_noloop.py`、`stage_decoder_loop.py`、`verify_kv_layout.py`。
- 旧脚本：`SolTTS.Core/scripts/quantize_models.py`、`simplify_models.py`、`standalone_converter.py`、`v1_converter.py`（.NET 侧遗留副本）。
- 情绪向量/语料工具：`tools/emotion/extract_tau.py`、`extract_tau_atri.py`、`decorrelate_tau.py`、`analyze_eval.py`、`install_emotion_vectors.py`、`proto_inject_test.py`、`verify_injection.py`；标注工具 `tools/emotion_annotation/{annotate.py,qwen_client.py,run_until_done.py,schema.py,emotions.json}`。
- 基准与实验工具：`tools/` 下的 .NET 工程（如 `audio_bench`、`audio_cmp`、`audio_regression`、`bert_bench`、`bert_gpu`、`decoder_bench`、`decoder_profile`、`dml_probe`、`emotion_bench`、`emotion_eval`、`emotion_invariant`、`ggml_probe`、`iy_sweep`、`kv_layout_ab`、`kv_pack_probe`、`kv_traffic`、`latency_bench`、`loop_verify`、`nbits_probe`、`quant_probe`、`runtime_ab`、`stream_check`、`stream_stress`、`xfer_probe`）及独立 Rust 探针 `tools/rust_probe`。
- 可选原生音频库 `native/sol_audio`（Rust cdylib，服务 .NET 的 `UseNativeAudio=true`）仍独立构建；Rust CLI 直接使用 `soltts-audio`，不依赖该 cdylib。
- .NET 推理参考实现（`SolTTS.Core`、`SolTTS.CLI`、`SolTTS.Web`、`SolTTS.Tests`）保留到 Rust 实现逐项验证完成。

## 6. 平台差异

| 方面 | Windows | Linux | macOS |
|---|---|---|---|
| 主 .NET 构建 | `dotnet build` / `publish.ps1` | `publish-linux.sh` | `publish-mac.sh`（arm64/x64） |
| Rust CLI 播放后端 | `soltts-cli --features playback` → CPAL/WASAPI 共享模式；`WasapiExclusiveMode` 仅作提示，不强制独占 | 同 feature → CPAL/ALSA；需要系统 ALSA 开发库才能编译 `cpal-backend` | 同 feature → CPAL/CoreAudio |
| 默认（无 `playback` feature） | 合成 + 写 WAV/PCM；播放请求给出警告，不失败 | 同左 | 同左 |
| 旧 .NET CLI 播放 | NAudio WASAPI（可独占）+ 可选低延迟锚点 | 外部管道播放器 `ffplay`/`play`/`pw-play`/`paplay`/`aplay` | 优先 `ffplay`/sox，缺失时 `afplay` 临时 WAV 回退 |
| 热键/控制台 | 控制台代码页切换 UTF-8；`SetConsoleCtrlHandler` 捕获 Ctrl+C/Ctrl+Break | 当前 locale；`signal(SIGINT)` | 同 Unix |
| 资源与运行库 | `.NET` 包复制 `onnxruntime.dll`/`onnxruntime_ggml.dll`；Rust runtime 的 ORT 动态库路径以 runtime 文档为准 | 需要对应平台的 ORT/ggml 库（`SolTTS.Core/third_party/README.md`） | CoreML 默认关闭；Metal 上的 ggml 插件同样需匹配库 |
| 参考音频路径 | `AudioPath` 绝对路径或当前目录存在路径优先，否则 `resources/avatars/{id}/references/` | 同左 | 同左 |

## 7. 验证状态与已知边界

- `soltts-cli` 的纯 Rust 部分（参数解析、配置加载/校验、输出路径规则、WAV/裸 PCM 写入、DSP/ring/playback 抽象）可独立编译与测试；`src/engine.rs` 是唯一依赖 `soltts-runtime` 公共入口（`soltts_runtime::V1TtsEngine::new()`）的适配层。
- `soltts-cli` 在 `soltts-runtime` 尚处占位/迁移期间，使用实现同一 `soltts_contract::TtsEngine` 契约的隔离验证替身完成了参数/交互/写文件/裸 PCM 流程验证；**这不等于真实模型推理已验证**。端到端语音合成依赖 `soltts-runtime` 的模型加载与资源文件，模型权重不在 Git 中；**未完成真实模型端到端验证前，不应声称推理链或全部 .NET 行为已在 Rust 中验证通过**。
- 若 `soltts-runtime` 的部分能力（例如 GPU provider、某些前端后端）尚未实现或仅部分实现，CLI 会原样传递 `TtsError` 并以非零退出码报告，不会伪造成功。
- `soltts-cli` 的默认构建在缺少本地音频设备或未启用 `playback` feature 时仍支持写 WAV/PCM（包括 `-o -` 的裸 `f32le` stdout），这是与旧 CLI 行为一致且更稳健的降级路径。
