# soltts-frontend

Text normalization, multilingual G2P (Chinese / English / Japanese / mixed),
the shared phoneme symbol inventory, and the BERT/Roberta frontend for SolTTS.
It is a Rust port of `SolTTS.Core/Frontend/` and preserves the legacy model-input
semantics rather than implementing a simplified pinyin converter.

The crate depends only on `soltts-contract` and pure-Rust crates; it never owns
ONNX sessions, HTTP servers, or CLI concerns.

## Modules

| Module | Legacy source | What it provides |
|---|---|---|
| `symbols` | `G2P/Common/Symbols.cs` | Exact positional 732-entry master symbol list (`get_id` maps unknown symbols to `UNK`, matching the legacy `Symbols.GetId`), punctuation table, `PUNCTUATION`. |
| `g2p` | `G2P/Common/IG2P.cs`, `English/TaggedTextParser.cs` | `G2p` trait, `G2pResult`, `PhoneLanguage`, `LanguageSegment`, `tagged_text::parse` for `{zh ...}` / `{en ...}` / `{ni3}` markers. |
| `text_norm` | `TextNorm/LanguageDetector.cs`, `Chinese/English/JapaneseTextNormalizer.cs` | `detect_mode`, `normalize_punctuation`, `split_sentences`; Chinese percentage/year/date/ordinal/decimal/integer normalization; English symbol/abbreviation/currency/phone/dimension/Roman/decade/score/date/time/comma/measurement/fraction/decimal/alphanumeric normalization; Japanese symbol/kanji-variant/punctuation normalization and punctuation post-replacement. |
| `chinese` | `G2P/Chinese/*`, `Utils/JiebaSegmenter.cs` | Jieba POS segmentation (DAG + route DP + POS HMM Viterbi over the shipped `jieba/` assets, including CRLF dictionary handling), opencpop vocabulary, Mandarin pinyin dictionary, custom dictionary precedence, polyphonic corrections, tone sandhi (`不`, `一`, neutral tone, third-tone), erhua, sentence-level pre-merge, and `{ni3}{hao3}` native mode. |
| `english` | `G2P/English/*` | CMUdict loading (variant filtering/skip list), custom + special dictionaries, single-letter spelling fallback, homograph POS rules, CamelCase/acronym splitting, possessive handling, `EnglishPosTagger` (averaged perceptron + past-marker refinement), `EnglishWordSegmenter` (Viterbi/n-gram), and a pure-Rust `EnglishNeuralG2p` that loads `checkpoint20.npz` (NPY via ZIP) and runs the GRU encoder-decoder. Priority modes `0` dictionary-first, `1` dictionary-only, `2` model-first. |
| `japanese` | `G2P/Japanese/JapaneseG2P.cs` | OpenJTalk dictionary directory validation (required files), text normalization, custom dictionary exact match, HTS label parsing and phoneme mapping, SP trimming, 512-entry FIFO cache, and an injectable `JapaneseLabelBackend` (`get_labels`) supplied by the runtime crate. |
| `bert` | `BERT/RobertaFeatureExtractor.cs`, `BERT/BertFeatureCache.cs` | `BertTokenizer` (HuggingFace-style `BertNormalizer` + `BertPreTokenizer` + WordPiece + `TemplateProcessing` from the shipped `tokenizer.json`), `repeats` alignment with the `[CLS]`/`[SEP]` slice, FIFO `BertFeatureCache` (256 entries by default, key includes `word2ph`), `BertSession` adapter trait, and `extract_for_g2p` (Chinese-segment merging with the legacy whitespace-alignment fix). |
| `facade` | `TtsEngineV1.cs` wiring | `load_g2p_resources`, `build_mixed_g2p`, `load_mixed_g2p` resolve `soltts_contract::Config` paths and construct the processors. |

## Design notes and intentional differences from the legacy .NET code

Code cannot silently succeed with wrong pronunciation when a resource or
backend is missing:

* Required dictionaries/files (`opencpop-strict.txt`, `mandarin_pinyin.dict`,
  `polyphonic.json`, jieba assets, `cmudict.dict`, `checkpoint20.npz`, OpenJTalk
  dictionary files, `tokenizer.json`) and any explicitly supplied optional
  resource path return `TtsError::ResourceMissing` / `ModelLoad` instead of
  falling back to defaults or empty dictionaries.
* `JapaneseG2p::process` returns `ResourceMissing` when no label backend is
  injected or the OpenJTalk dictionary is incomplete. The legacy implementation
  silently produced `SP` or fell back to Chinese, which is indistinguishable from
  a valid result.
* `MixedLanguageG2p` returns `ResourceMissing` instead of falling back to Chinese
  when Japanese text is routed but no Japanese processor is loaded.
* `BertFeatureExtractor::extract` returns `ResourceMissing` if no `BertSession`
  is injected; it never fabricates zero features.
* Missing resources are reported through `TtsError` rather than `Console.WriteLine`.

Behavioral differences that are preserved as deterministic improvements:

* Han-span context detection is local to adjacent kana runs. The legacy version
  fell back to "any kana in the input makes every Han span Japanese", which
  misclassified Chinese outside a Japanese title.
* The dominant-language fallback uses a fixed `Chinese -> English -> Japanese`
  order instead of `HashSet.First()`.
* Error conditions in `MixedLanguageG2p` are `TtsError::Validation` errors
  instead of `InvalidOperationException`.

## Resource layout

The crate reads the same files as the .NET frontend; see
`docs/RUST_MIGRATION.md` for the directory tree. Tests use only repository
dictionaries, tokenizer JSON, and the small `checkpoint20.npz`; the large
`roberta.onnx` model is not required because the session is injected.

## Development

```bash
cd crates/soltts-frontend
cargo fmt --check
cargo check --all-targets
cargo test
```

The crate currently carries its own `[workspace]` table so it can be built and
tested before the root workspace lists it as a member. Remove that table when
integrating into the root workspace.
