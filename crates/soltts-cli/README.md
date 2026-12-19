# soltts-cli

Command-line and interactive TTS client for SolTTS, compatible with the legacy
`SolTTS.CLI/Program.cs` (`sol-cli`).

The binary is named `sol-cli` and uses only the public interfaces of
`soltts-contract`, `soltts-runtime` and `soltts-audio`.

## Build

```bash
# From the repository root once this crate is part of the workspace
cargo build --release -p soltts-cli
cargo test -p soltts-cli

# Local device playback (CPAL: WASAPI shared on Windows, CoreAudio on macOS,
# ALSA on Linux) is an opt-in feature
cargo build --release -p soltts-cli --features playback
```

While the crate carries its own `[workspace]` table (migration period), run
`cargo build`/`cargo test` from inside `crates/soltts-cli`.

## Usage

```bash
sol-cli -c config.yaml -O out.wav -- "今天天气真好。"
sol-cli -s -- "今天天气真好。"                  # streaming playback + saved output
sol-cli -e happy -a 0.35 -O happy.wav -- "今天天气真好呀。"
sol-cli -e "happy:0.6,shy:0.4" -a 0.35 -O blend.wav -- "能和你一起走真开心。"
sol-cli -o - -- "hello" > out.pcm              # raw 32 kHz mono f32le on stdout
sol-cli --play -O out.wav -- "你好"            # synthesize, play if a device exists, save
```

Run `sol-cli --help` for the full option and interactive command list.
Interactive mode starts when no text is given, and supports `/avatar`,
`/avatars`, `/ref`, `/refs`, `/emotion`, `/stream`, `/output`, `/priority`,
`/langs`, `/reload`, `/help`, and `/exit`.

## Option compatibility

| Legacy flag | Status | Notes |
|---|---|---|
| `-c`, `--config <path>` | Compatible | Missing file is created with defaults (legacy `LoadOrCreate`); `--flag=value` accepted. |
| `-o`, `-O`, `--output <path>` | Compatible + extended | Directory/no-extension handling and `{avatar}_{timestamp}.wav` naming preserved. `-` writes raw `f32le` PCM to stdout. |
| `-s`, `--stream` | Compatible | Streaming synthesis, DSP pipeline, optional device playback, and WAV/PCM saving. |
| `-p`, `--priority <0\|1\|2>` | Compatible, stricter | Invalid values are rejected with exit code 2 instead of ignored. |
| `-L`, `--langs <l1[,l2]>` | Compatible | Validated against `zh`/`en`/`ja`, at most two entries. |
| `--debug` | Compatible | Forces `DebugMode` and prints a config summary. |
| `-e`, `--emotion <name>` | Compatible | IDs, Chinese names, aliases, and weighted blends; baseline disables injection. |
| `-a`, `--emotion-alpha <f>` | Compatible, stricter | Validated to `0..=1.5`. |
| `-h`, `--help`, `/?` | Compatible | Prints usage and exits 0. |
| `--` | Compatible | Following arguments are joined as text. |
| `--pcm` | Added | Write raw `f32le` PCM instead of WAV; `.pcm` output extension also selects raw PCM. |
| `--play` | Added | Attempt device playback for non-streaming synthesis; warns and still writes output when unavailable. |

Exit codes: `0` success, `1` engine/model/resource/inference/I/O failure,
`2` usage/config/validation failure, `130` cancelled (Ctrl+C).

## Playback fallback

When built without `--features playback` or when no output device can be
opened, `-s` and `--play` still synthesize and write WAV/PCM (including
`-o -` stdout PCM) and print a clear one-line diagnostic. They do not fail.

## Runtime dependency

`src/engine.rs` is a one-line adapter that constructs the engine from the
`soltts-runtime` public API. If the runtime crate's constructor changes, only
that adapter needs updating; the rest of the CLI depends solely on
`soltts_contract::TtsEngine`.
