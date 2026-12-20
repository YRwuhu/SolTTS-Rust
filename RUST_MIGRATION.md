# SolTTS Rust 重构：构建与迁移状态

本文档说明 SolTTS 从 .NET 10 实现向 Rust workspace 迁移时的 crate 划分、构建方式、运行配置、资源目录布局、尚未迁移的 Python 工具，以及平台差异。**它是迁移状态记录，不是“全部完成”的声明**：以下“已完成 / 部分完成 / 未迁移”均以仓库当前代码为准。

## 1. Crate 划分

| Crate | 路径 | 职责与状态 |
|---|---|---|
| `soltts-contract` | `crates/soltts-contract/` | 共享配置、请求/结果、音频、情绪、`TtsEngine`、`TtsError` 与流式 control 契约；契约测试通过。 |
| `soltts-frontend` | `crates/soltts-frontend/` | 文本规范化、中/英/日 G2P、tokenizer 与 BERT 特征；legacy behavior 测试通过。 |
| `soltts-audio` | `crates/soltts-audio/` | WAV、PCM、DSP、流式写入、ring buffer 与可选播放后端；测试通过。 |
| `soltts-runtime` | `crates/soltts-runtime/` | V1 ONNX CPU/GPU 推理、整句/流式合成、前端适配和情绪 blend；本机权重下 CPU 合成及流式 e2e 测试通过。 |
| `soltts-server` | `crates/soltts-server/` | `/api/tts` HTTP API、现有 WebUI 托管、配置/音色/情绪接口；默认工厂已连接真实 `V1TtsEngine`。converter 仍调用 Python 工具。 |
| `soltts-cli` | `crates/soltts-cli/` | CLI 与交互式合成，经公共 runtime trait 调用模型并写 WAV/PCM；测试通过。 |

根 Cargo workspace 包含以上六个 crate；`native/sol_audio` 保持独立 cdylib。旧 .NET 工程（`SolTTS.Core`、`SolTTS.CLI`、`SolTTS.Web`、`SolTTS.Tests`）继续保留，Rust 迁移仍在进行，不宣称与 .NET 全面等价。

## 2. 构建命令

工具链由根 `rust-toolchain.toml` 指定为 nightly，workspace 的 `rust-version` 为 1.92。仓库根目录运行：

```bash
cargo fmt --all -- --check
cargo check --workspace
cargo test --workspace
cargo build --release --workspace
```

运行 Rust server 和 CLI：

```bash
cargo run --release -p soltts-server -- --config config.yaml
cargo run --release -p soltts-cli -- --config config.yaml -O out.wav -- "今天天气真好。"
```

启用可选 CPAL 播放后端：

```bash
cargo run --release -p soltts-cli --features playback -- -s -- "今天天气真好。"
```

Rust runtime 需要 `resources/` 中的 V1 ONNX 权重和共享资源。它们不纳入 Git；没有这些文件时真实 server 工厂会在启动阶段返回模型加载错误。模型转换器、Python 转换脚本、实验/基准工具以及独立的 `native/sol_audio` 尚未迁移到 workspace；后者仍可在自身目录单独构建。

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
│       ├── t2s_stage_decoder_loop.onnx             # 可选，flat loop fallback
│       ├── t2s_stage_decoder_loop_kvlayout.onnx    # 可选，native-KV loop（优先）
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

- Rust workspace 的 contract、frontend、audio、runtime、server 与 CLI 已统一构建；旧 .NET 工程保留。
- 本次工作树包含 `resources/models_v1/atri`、HuBERT、speaker encoder、RoBERTa、G2P 和参考音频等本地资源（Git 未跟踪）。`cargo test -p soltts-runtime --test e2e_local -- --nocapture` 在 CPU 下实测整句与流式输出，包含末尾 6,400 个零样本；`UseStageDecoderLoopModel` 已覆盖真实的 rank-0 `loop_max_steps`/`loop_cond_init` 输入。
- Rust server 真实工厂启动后，HTTP 冒烟验证得到：`/` 返回 200 和 WebUI HTML；`POST /api/tts/predict` 返回 200、`audio/wav`、RIFF 数据；`GET /api/tts/predict-stream` 返回 200、`audio/pcm`、32,000 Hz、f32le 数据。workspace 测试也覆盖 32 kHz mono f32le、WAV、错误状态、serde/config 和 emotion blend。
- 缺少本地模型权重时，runtime e2e 测试会跳过真实推理，server 默认工厂也无法启动；该情况不是成功的端到端验证。
- 模型转换、部分 GPU/provider 组合、全部平台行为和 .NET 逐项兼容仍未全部验证。
- Rust 性能实测（Ryzen 5 5500、RX 5500 XT、ORT 1.30 + ggml 0.2.0）：同一句 `你好。` 在 warm-up 后，per-token CPU 解码约 1.45–1.57 秒，loop decoder CPU 约 0.72–0.85 秒；loop + Vulkan vocoder 约 0.59–1.0 秒。不同采样的 token 数不同，结果不是逐样本一致的同音频基准；没有测到 100 倍提升，不宣称该数字。
- 整合包由 `.\pack-rust.ps1` 生成，输出 `releases/SolTTS-Rust-20261220`。包内 ATRI 只是可替换的测试音色；模型转换和 Python 转换环境仍不在包内。
