# SolTTS Rust Windows Bundle

This Windows x64 bundle starts the Rust HTTP server with the models, voice
resources, dictionaries, emotion vectors, ONNX Runtime, and WebUI found in the
packaging workspace. ATRI is one included test voice; the bundle format is
voice agnostic. The optimized Windows runtime uses the native-KV loop decoder
when present. No Rust or .NET installation is needed. Windows needs the
Microsoft Visual C++ 2015–2022 Redistributable (x64).

1. Extract the complete folder.
2. Double-click `Start-SolTTS.cmd`.
3. Wait for the server to load the models. The WebUI opens at
   `http://127.0.0.1:5000`.
4. Close the server console to stop SolTTS.

The bundle includes `sol-cli.exe` for command-line synthesis. The example below
uses the included ATRI test voice. From this folder, run:

```powershell
.\sol-cli.exe --config .\config.yaml -O .\atri.wav -- "你好。"
```

The bundle uses the included `config.yaml`; `ResourcesDir` is relative to this
folder. The T2S loop decoder is enabled to reduce per-token runtime calls. The
ggml provider uses Vulkan when available and can fall back to CPU. A synthetic
single-sentence benchmark on Ryzen 5 5500 + RX 5500 XT measured the optimized
configuration around 0.6-1.0 s after warm-up, versus 1.4-1.6 s for the previous
per-token decoder on the same text. Startup model loading remains 10-14 s.
The bundle is Windows x64 and includes the resources present in the build
workspace. The WebUI model converter is included under `tools/converter` with
an embedded CPU Python runtime. Open the converter page and provide matching
GPT-SoVITS `.ckpt` and `.pth` files; converted ONNX files are written into the
bundle's resources directory. Conversion needs several GB of temporary disk
space and can take several minutes. The converter workflow itself remains the
existing Python tool; model conversion has not been rewritten in Rust.
