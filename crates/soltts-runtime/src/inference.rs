//! GPT-SoVITS v2ProPlus V1 ONNX inference engine (port of
//! `SolTTS.Core/Core/InferenceEngineV1.cs`).
//!
//! # Model node and tensor map (shipped `resources/models_v1/atri/`)
//!
//! | Model | Inputs | Outputs |
//! |---|---|---|
//! | `prompt_encoder.onnx` | `ref_audio f32[1,N]`, `sv_emb f32[1,20480]` | `ge f32[N,1024,1]`, `ge_advanced f32[N,512,1]` |
//! | `t2s_encoder.onnx` | `ref_seq i64[1,R]`, `text_seq i64[1,T]`, `ref_bert f32[R,1024]`, `text_bert f32[T,1024]`, `ssl_content f32[1,768,S]` | `x f32[1,*,512]`, `prompts i64[1,*]` |
//! | `t2s_first_stage_decoder.onnx` | `x`, `prompts` | `y i64[1,P+1]`, `y_emb f32[1,P,512]`, `present_k/v_layer_0..23` |
//! | `t2s_first_stage_decoder_kvlayout.onnx` | same | `present_k/v_*` native layout `K[1,16,32,S]`, `V[1,16,S,32]` |
//! | `t2s_stage_decoder.onnx` | `iy i64[1,L]`, `iy_emb f32[1,L-1,512]`, `past_k/v_layer_0..23 f32[S,1,512]` | `y i64[1,L+1]`, `y_emb f32[1,L,512]`, `stop_condition_tensor bool[]`, `present_k/v_*` |
//! | `t2s_stage_decoder_kvlayout.onnx` | native `past_k/v` | native `present_k/v` |
//! | `t2s_stage_decoder_qkv.onnx` | same as flat stage decoder | same as flat stage decoder (fused QKV slice) |
//! | `t2s_stage_decoder_loop.onnx` | `loop_max_steps i64[]`, `loop_cond_init bool[]`, `iy`, `iy_emb`, `past_k/v_*` | `y_out`, `y_emb_out`, `present_k/v_*_out` (up to 500 steps in-graph) |
//! | `vits.onnx` | `text_seq i64[1,T]`, `pred_semantic i64[1,1,L]`, `ge f32[1,1024,1]`, `ge_advanced f32[1,512,1]` (or `ref_audio f32[1,N]` fallback) | `audio f32[total]` |
//! | shared `hubert/chinese-hubert-base_full.onnx` | `input_values f32[1,N]` | `last_hidden_state f32[1,768,T]` (or `[1,T,768]`, transposed here) |
//! | shared `speaker_encoder.onnx` | `waveform f32[1,N]` | `embedding f32[1,20480]` |
//!
//! # Observable behavior preserved
//!
//! * Decoder sampling (top-k 15, temperature 1.35, Gumbel-style noise) is baked
//!   into the exported graphs via `RandomNormalLike`/`Softmax`/`ArgMax`;
//!   `NoiseScale`/`Temperature`/`TopK` are carried in `TtsOptions` and
//!   validated but, as in the C# reference, never fed into the model.
//! * EOS/token checks, retry budgets, EOS-first-token cap (12), graceful
//!   degradation to the longest token sequence, stripping after the first EOS
//!   and zeroing the final token.
//! * Language-aware minimum expected token thresholds.
//! * KV cache layout pairing (native first-stage + native stage, QKV fused,
//!   loop model) and CPU fallbacks with logged reasons.
//! * Speed stretching of semantic tokens for the VITS vocoder.

use std::path::Path;
use std::sync::Arc;

use ort::session::Session;
use ort::value::Tensor;
use soltts_contract::{Config, TtsError, TtsOptions};
use soltts_frontend::g2p::PhoneLanguage;

/// First-stage decoder output: `(y, y_shape, y_emb, y_emb_shape, kv)`.
type FirstStageOutput = (Vec<i64>, Vec<i64>, Vec<f32>, Vec<i64>, KvCache);
/// Loop decoder output: `(y, y_shape, y_emb, y_emb_shape, kv)`.
type LoopOutput = (Vec<i64>, Vec<i64>, Vec<f32>, Vec<i64>, KvCache);

use crate::ort_runtime::{
    check_shape, ort_infer_err, tensor_bool_scalar, tensor_f32, tensor_f32_view, tensor_i64,
    tensor_i64_scalar, tensor_i64_view, LockedSession, OrtRuntime, OrtRuntimeConfig, ProviderKind,
};

/// Number of transformer layers in the GPT-SoVITS v2ProPlus T2S decoder.
pub const KV_LAYER_COUNT: usize = 24;
/// Dimension of a single attention head in the native KV layout.
pub const HEAD_DIM: usize = 32;
/// Number of attention heads in the native KV layout.
pub const KV_HEADS: usize = 16;
/// First token id treated as EOS (vocabulary is 1025 entries, 0..=1024).
pub const EOS_TOKEN_ID: i64 = 1024;
/// Maximum tokens generated in the stage decoder loop / loop model budget.
pub const MAX_STAGE_STEPS: usize = 500;
/// Maximum number of EOS first tokens before treating sampling as anomalous.
pub const MAX_EOS_FIRST_TOKEN_RETRIES: usize = 12;

/// Decoder KV layout variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvLayout {
    /// `[S, 1, 512]` flat cache.
    Flat,
    /// `K=[1,16,32,S]`, `V=[1,16,S,32]`.
    Native,
}

/// Decoder variant selected at load time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoderVariant {
    Flat,
    NativeKv,
    QkvFused,
    Loop,
}

/// Immutable T2S model sessions shared by all requests.
pub struct T2sModels {
    pub encoder: LockedSession,
    pub first_stage: LockedSession,
    pub stage: LockedSession,
    pub stage_loop: Option<LockedSession>,
    pub kv_layout: KvLayout,
    pub stage_variant: DecoderVariant,
    pub loop_variant: bool,
}

/// VITS vocoder session.
pub struct VocoderModel {
    pub session: LockedSession,
    pub provider: ProviderKind,
    /// Whether the model accepts `ge`/`ge_advanced` (false means it uses the
    /// `ref_audio` fallback input).
    pub uses_ge: bool,
}

/// Prompt encoder session (`ge` / `ge_advanced`).
pub struct PromptEncoderModel {
    pub session: LockedSession,
}

/// HuBERT content encoder.
pub struct HubertModel {
    pub session: LockedSession,
    /// Input name (`input_values` for the full model, `source` for base).
    pub input_name: &'static str,
    /// Output tensor is stored as `[1, 768, T]` (no transpose required).
    pub is_feature_first: bool,
}

/// Speaker verification encoder (`embedding` 20480-d).
pub struct SpeakerEncoderModel {
    pub session: LockedSession,
}

/// All models needed by the V1 inference chain.
pub struct V1Models {
    pub t2s: T2sModels,
    pub vocoder: VocoderModel,
    pub prompt_encoder: Option<PromptEncoderModel>,
    pub hubert: HubertModel,
    pub speaker_encoder: SpeakerEncoderModel,
    pub bert: Option<BertModel>,
    pub ort: Arc<OrtRuntime>,
}

/// RoBERTa/BERT feature model session (`phone_features`, f16 or f32 output).
pub struct BertModel {
    pub session: LockedSession,
    pub model_path: std::path::PathBuf,
}

pub struct ModelLoadOutcome {
    pub models: V1Models,
    pub diagnostics: Vec<String>,
}

fn present_k(layer: usize) -> String {
    format!("present_k_layer_{layer}")
}
fn present_v(layer: usize) -> String {
    format!("present_v_layer_{layer}")
}
fn past_k(layer: usize) -> String {
    format!("past_k_layer_{layer}")
}
fn past_v(layer: usize) -> String {
    format!("past_v_layer_{layer}")
}

fn validate_layers(session: &Session, model: &str, path: &Path) -> Result<(), TtsError> {
    for layer in 0..KV_LAYER_COUNT {
        for name in [present_k(layer), present_v(layer)] {
            if !session.outputs().iter().any(|o| o.name() == name) {
                return Err(TtsError::model_load(
                    model,
                    format!(
                        "model '{}' is missing KV output '{name}' (expected 24 layers)",
                        path.display()
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn validate_stage_inputs(session: &Session, model: &str, path: &Path) -> Result<(), TtsError> {
    for layer in 0..KV_LAYER_COUNT {
        for name in [past_k(layer), past_v(layer)] {
            if !session.inputs().iter().any(|i| i.name() == name) {
                return Err(TtsError::model_load(
                    model,
                    format!(
                        "model '{}' is missing KV input '{name}' (expected 24 layers)",
                        path.display()
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn load_optional_model(
    rt: &OrtRuntime,
    config: &Config,
    path: &Path,
    label: &str,
    ort_cfg: &OrtRuntimeConfig,
    diagnostics: &mut Vec<String>,
) -> Result<Option<LockedSession>, TtsError> {
    if !path.is_file() {
        diagnostics.push(format!(
            "{label}: '{}' not found; feature unavailable",
            path.display()
        ));
        return Ok(None);
    }
    match rt.load_default(config, path, ort_cfg) {
        Ok(loaded) => {
            for msg in &loaded.fallbacks {
                diagnostics.push(format!("{label}: {msg}"));
            }
            if loaded.provider != ProviderKind::Cpu {
                diagnostics.push(format!(
                    "{label}: loaded on {} ({})",
                    loaded.provider,
                    path.display()
                ));
            }
            Ok(Some(LockedSession::new(loaded)))
        }
        Err(e) => Err(e),
    }
}

/// Load the V1 model set from `model_dir` plus shared HuBERT / speaker
/// encoder paths.
///
/// Mirrors `InferenceEngineV1.LoadModels` including the pairing rules:
/// * native-KV decoders require both `t2s_stage_decoder_kvlayout.onnx` and
///   `t2s_first_stage_decoder_kvlayout.onnx`; if one is missing both fall back
///   to the shipped flat pair;
/// * stage decoder preference: native -> QKV fused -> flat;
/// * loop decoder is optional and only loaded when
///   `config.use_stage_decoder_loop_model` is true and the file exists;
/// * prompt encoder is optional (only loaded if the file exists);
/// * the vocoder tries the ggml plugin EP first when `use_vocoder_ggml`, then
///   falls back to CoreML/CPU with every reason recorded.
pub fn load_v1_models(
    config: &Config,
    model_dir: &Path,
    hubert_path: &Path,
    speaker_encoder_path: &Path,
    bert_path: &Path,
    ort_cfg: &OrtRuntimeConfig,
) -> Result<ModelLoadOutcome, TtsError> {
    let rt = OrtRuntime::global(ort_cfg)?;
    let mut diagnostics = Vec::new();
    diagnostics.push(format!(
        "[ONNX Runtime] loaded '{}' (api version {})",
        rt.ort_library_path().display(),
        ort::MINOR_VERSION
    ));

    if !model_dir.is_dir() {
        return Err(TtsError::model_load(
            "v1",
            format!(
                "V1 TTS model directory not found: '{}'. Ensure resources/models_v1/<avatar> exists and contains the selected voice model.",
                model_dir.display()
            ),
        ));
    }

    // --- Required T2S encoder ---
    let enc_path = model_dir.join("t2s_encoder.onnx");
    if !enc_path.is_file() {
        return Err(TtsError::model_load(
            "t2s_encoder",
            format!("model file not found: '{}'", enc_path.display()),
        ));
    }
    let enc_loaded = rt.load_default(config, &enc_path, ort_cfg)?;
    validate_signature_chain(
        "t2s_encoder",
        &enc_path,
        &enc_loaded.session,
        &[
            "ref_seq",
            "text_seq",
            "ref_bert",
            "text_bert",
            "ssl_content",
        ],
        &["x", "prompts"],
    )?;
    diagnostics.extend(prefix_fallbacks("t2s_encoder", &enc_loaded.fallbacks));
    let encoder = LockedSession::new(enc_loaded);

    // --- Decoder pairing decision ---
    let flat_loop_path = model_dir.join("t2s_stage_decoder_loop.onnx");
    let native_loop_path = model_dir.join("t2s_stage_decoder_loop_kvlayout.onnx");
    let loop_path = if native_loop_path.is_file() {
        native_loop_path.clone()
    } else {
        flat_loop_path
    };
    let loop_requested = config.use_stage_decoder_loop_model;
    let loop_available = loop_requested && loop_path.is_file();
    if loop_requested && !loop_path.is_file() {
        diagnostics.push(format!(
            "[StageDecoder] Loop model not found, falling back to per-token path: {}",
            loop_path.display()
        ));
    }
    let native_stage = model_dir.join("t2s_stage_decoder_kvlayout.onnx");
    let native_first = model_dir.join("t2s_first_stage_decoder_kvlayout.onnx");
    // The native-KV loop variant accepts the same native KV layout as the
    // native first-stage decoder. The flat loop remains the fallback.
    let loop_uses_native = loop_available && loop_path == native_loop_path;
    let mut use_native =
        config.use_native_kv_layout && native_stage.is_file() && native_first.is_file();
    if use_native && loop_available && !loop_uses_native {
        diagnostics.push(
            "[Decoder] UseStageDecoderLoopModel uses the flat KV layout; selecting the flat first-stage decoder"
                .to_string(),
        );
        use_native = false;
    }
    if config.use_native_kv_layout && !use_native && !loop_available {
        diagnostics.push(
            "[Decoder] UseNativeKvLayout is on but only one native-KV model is present; using the shipped pair."
                .to_string(),
        );
    }

    // --- First stage decoder (native -> flat) ---
    let flat_first_path = model_dir.join("t2s_first_stage_decoder.onnx");
    let mut kv_layout = KvLayout::Flat;
    let first_loaded = if use_native {
        match rt.load_default(config, &native_first, ort_cfg) {
            Ok(loaded) => {
                validate_signature_chain(
                    "t2s_first_stage_decoder_kvlayout",
                    &native_first,
                    &loaded.session,
                    &["x", "prompts"],
                    &["y", "y_emb"],
                )?;
                validate_layers(
                    &loaded.session,
                    "t2s_first_stage_decoder_kvlayout",
                    &native_first,
                )?;
                diagnostics.extend(prefix_fallbacks(
                    "first_stage_decoder(native)",
                    &loaded.fallbacks,
                ));
                kv_layout = KvLayout::Native;
                loaded
            }
            Err(e) => {
                diagnostics.push(format!(
                    "[FirstStageDecoder] native KV model failed to load; falling back to flat graph: {e}"
                ));
                load_required_flat_first(&rt, config, &flat_first_path, ort_cfg, &mut diagnostics)?
            }
        }
    } else {
        load_required_flat_first(&rt, config, &flat_first_path, ort_cfg, &mut diagnostics)?
    };
    let first_stage = LockedSession::new(first_loaded);

    // --- Stage decoder (native -> qkv -> flat) ---
    let flat_stage_path = model_dir.join("t2s_stage_decoder.onnx");
    let qkv_stage_path = model_dir.join("t2s_stage_decoder_qkv.onnx");
    let mut stage_variant = DecoderVariant::Flat;
    let mut first_stage = first_stage;
    let mut stage_loaded = if kv_layout == KvLayout::Native {
        match load_stage(
            &rt,
            config,
            &native_stage,
            "t2s_stage_decoder_kvlayout",
            ort_cfg,
            &mut diagnostics,
        ) {
            Ok(loaded) => {
                stage_variant = DecoderVariant::NativeKv;
                Some(loaded)
            }
            Err(e) => {
                diagnostics.push(format!(
                    "[StageDecoder] native KV model failed to load; falling back to the flat pair: {e}"
                ));
                // Pairing rule: the first-stage decoder must use the same KV
                // layout as the stage decoder. Reload the flat first stage.
                let flat_first = load_required_flat_first(
                    &rt,
                    config,
                    &flat_first_path,
                    ort_cfg,
                    &mut diagnostics,
                )?;
                first_stage = LockedSession::new(flat_first);
                kv_layout = KvLayout::Flat;
                None
            }
        }
    } else {
        None
    };
    let stage_loaded = match stage_loaded.take() {
        Some(l) => l,
        None => {
            if config.use_fused_qkv_decoder && qkv_stage_path.is_file() {
                match load_stage(
                    &rt,
                    config,
                    &qkv_stage_path,
                    "t2s_stage_decoder_qkv",
                    ort_cfg,
                    &mut diagnostics,
                ) {
                    Ok(loaded) => {
                        stage_variant = DecoderVariant::QkvFused;
                        loaded
                    }
                    Err(e) => {
                        diagnostics.push(format!(
                            "[StageDecoder] QKV fused model failed to load; falling back to flat graph: {e}"
                        ));
                        load_required_flat_stage(
                            &rt,
                            config,
                            &flat_stage_path,
                            ort_cfg,
                            &mut diagnostics,
                        )?
                    }
                }
            } else {
                load_required_flat_stage(&rt, config, &flat_stage_path, ort_cfg, &mut diagnostics)?
            }
        }
    };
    let stage = LockedSession::new(stage_loaded);

    // --- Optional loop decoder ---
    let mut stage_loop = None;
    let mut loop_variant = false;
    if loop_available {
        // The loop graph exports rank-0 scalar controls. Validate the model
        // signature before selecting it so a mismatched export cannot make
        // synthesis unavailable.
        let loop_input_ok = Session::builder(rt.environment())
            .ok()
            .and_then(|mut builder| builder.commit_from_file(&loop_path).ok())
            .is_some_and(|session| {
                session
                    .inputs()
                    .iter()
                    .find(|input| input.name() == "loop_max_steps")
                    .is_some_and(|input| {
                        let meta = crate::ort_runtime::TensorMeta::from_outlet(input);
                        meta.shape.is_empty()
                    })
            });
        if !loop_input_ok {
            diagnostics.push(
                "[StageDecoder] Loop model has a non-scalar loop_max_steps input; falling back to per-token decoder."
                    .to_string(),
            );
        }
        let loop_loaded = if loop_input_ok {
            rt.load_default(config, &loop_path, ort_cfg)
        } else {
            Err(TtsError::inference("loop_max_steps input is not scalar"))
        };
        match loop_loaded {
            Ok(loaded) => {
                validate_loop_signature(&loop_path, &loaded.session)?;
                diagnostics.extend(prefix_fallbacks("stage_decoder_loop", &loaded.fallbacks));
                diagnostics.push(format!(
                    "[StageDecoder] Loaded loop model: {}",
                    loop_path.display()
                ));
                stage_loop = Some(LockedSession::new(loaded));
                loop_variant = true;
                stage_variant = DecoderVariant::Loop;
            }
            Err(e) => {
                diagnostics.push(format!(
                    "[StageDecoder] Loop model load failed, falling back to per-token: {e}"
                ));
            }
        }
    }

    // --- VITS vocoder (required) ---
    let vits_path = model_dir.join("vits.onnx");
    if !vits_path.is_file() {
        return Err(TtsError::model_load(
            "vits",
            format!("model file not found: '{}'", vits_path.display()),
        ));
    }
    let vits_loaded = rt.load_vocoder_with_fallback(config, &vits_path, ort_cfg)?;
    validate_vocoder_signature(&vits_path, &vits_loaded.session)?;
    for msg in &vits_loaded.fallbacks {
        diagnostics.push(format!("vits: {msg}"));
    }
    let vocoder_provider = vits_loaded.provider.clone();
    if vocoder_provider != ProviderKind::Cpu {
        diagnostics.push(format!(
            "[CPU+GPU hybrid] Vocoder is using {} ({})",
            vocoder_provider,
            vits_path.display()
        ));
    }
    let uses_ge = vits_loaded
        .session
        .inputs()
        .iter()
        .any(|i| i.name() == "ge")
        && vits_loaded
            .session
            .inputs()
            .iter()
            .any(|i| i.name() == "ge_advanced");
    let vocoder = VocoderModel {
        session: LockedSession::new(vits_loaded),
        provider: vocoder_provider,
        uses_ge,
    };

    // --- Optional prompt encoder ---
    let prompt_path = model_dir.join("prompt_encoder.onnx");
    let prompt_encoder = match load_optional_model(
        &rt,
        config,
        &prompt_path,
        "prompt_encoder",
        ort_cfg,
        &mut diagnostics,
    )? {
        Some(locked) => {
            locked.with_session(|s| {
                validate_signature_chain(
                    "prompt_encoder",
                    &prompt_path,
                    s,
                    &["ref_audio", "sv_emb"],
                    &["ge", "ge_advanced"],
                )
            })?;
            Some(PromptEncoderModel { session: locked })
        }
        None => None,
    };

    // --- Optional BERT/RoBERTa model (legacy engine falls back to zero features) ---
    let bert_path = bert_path.to_path_buf();
    let bert = if bert_path.is_file() {
        let loaded = rt.load_default(config, &bert_path, ort_cfg)?;
        validate_signature_chain(
            "roberta",
            &bert_path,
            &loaded.session,
            &["input_ids", "attention_mask", "repeats"],
            &[],
        )?;
        diagnostics.extend(prefix_fallbacks("roberta", &loaded.fallbacks));
        Some(BertModel {
            session: LockedSession::new(loaded),
            model_path: bert_path,
        })
    } else {
        diagnostics.push(format!(
            "[BERT] model not found at '{}'; BERT features disabled",
            bert_path.display()
        ));
        None
    };

    // --- Required HuBERT ---
    if !hubert_path.is_file() {
        return Err(TtsError::model_load(
            "hubert",
            format!(
                "HuBERT model not found: '{}'. Ensure resources/shared/v1_extra/hubert/chinese-hubert-base_full.onnx exists.",
                hubert_path.display()
            ),
        ));
    }
    let hubert_loaded = rt.load_default(config, hubert_path, ort_cfg)?;
    diagnostics.extend(prefix_fallbacks("hubert", &hubert_loaded.fallbacks));
    let input_name = if hubert_loaded
        .session
        .inputs()
        .iter()
        .any(|i| i.name() == "input_values")
    {
        "input_values"
    } else if hubert_loaded
        .session
        .inputs()
        .iter()
        .any(|i| i.name() == "source")
    {
        "source"
    } else {
        let actual: Vec<String> = hubert_loaded
            .session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        return Err(TtsError::model_load(
            "hubert",
            format!(
                "model '{}' has no 'input_values' or 'source' input; inputs: {actual:?}",
                hubert_path.display()
            ),
        ));
    };
    let hubert = HubertModel {
        session: LockedSession::new(hubert_loaded),
        input_name,
        is_feature_first: true,
    };

    // --- Required speaker encoder ---
    if !speaker_encoder_path.is_file() {
        return Err(TtsError::model_load(
            "speaker_encoder",
            format!(
                "Speaker encoder model not found: '{}'. Ensure resources/shared/v1_extra/speaker_encoder.onnx exists.",
                speaker_encoder_path.display()
            ),
        ));
    }
    let sv_loaded = rt.load_default(config, speaker_encoder_path, ort_cfg)?;
    diagnostics.extend(prefix_fallbacks("speaker_encoder", &sv_loaded.fallbacks));
    validate_signature_chain(
        "speaker_encoder",
        speaker_encoder_path,
        &sv_loaded.session,
        &["waveform"],
        &[],
    )?;
    let speaker_encoder = SpeakerEncoderModel {
        session: LockedSession::new(sv_loaded),
    };

    Ok(ModelLoadOutcome {
        models: V1Models {
            t2s: T2sModels {
                encoder,
                first_stage,
                stage,
                stage_loop,
                kv_layout,
                stage_variant,
                loop_variant,
            },
            vocoder,
            prompt_encoder,
            hubert,
            speaker_encoder,
            bert,
            ort: rt,
        },
        diagnostics,
    })
}

fn prefix_fallbacks(label: &str, fallbacks: &[String]) -> Vec<String> {
    fallbacks.iter().map(|m| format!("{label}: {m}")).collect()
}

fn validate_signature_chain(
    model: &str,
    path: &Path,
    session: &Session,
    expected_inputs: &[&str],
    expected_outputs: &[&str],
) -> Result<(), TtsError> {
    crate::ort_runtime::validate_signature(model, path, session, expected_inputs, expected_outputs)
}

fn load_required_flat_first(
    rt: &OrtRuntime,
    config: &Config,
    path: &Path,
    ort_cfg: &OrtRuntimeConfig,
    diagnostics: &mut Vec<String>,
) -> Result<crate::ort_runtime::LoadedSession, TtsError> {
    if !path.is_file() {
        return Err(TtsError::model_load(
            "t2s_first_stage_decoder",
            format!("model file not found: '{}'", path.display()),
        ));
    }
    let loaded = rt.load_default(config, path, ort_cfg)?;
    validate_signature_chain(
        "t2s_first_stage_decoder",
        path,
        &loaded.session,
        &["x", "prompts"],
        &["y", "y_emb"],
    )?;
    validate_layers(&loaded.session, "t2s_first_stage_decoder", path)?;
    diagnostics.extend(prefix_fallbacks("first_stage_decoder", &loaded.fallbacks));
    Ok(loaded)
}

fn load_required_flat_stage(
    rt: &OrtRuntime,
    config: &Config,
    path: &Path,
    ort_cfg: &OrtRuntimeConfig,
    diagnostics: &mut Vec<String>,
) -> Result<crate::ort_runtime::LoadedSession, TtsError> {
    if !path.is_file() {
        return Err(TtsError::model_load(
            "t2s_stage_decoder",
            format!("model file not found: '{}'", path.display()),
        ));
    }
    let loaded = load_stage(rt, config, path, "t2s_stage_decoder", ort_cfg, diagnostics)?;
    Ok(loaded)
}

fn load_stage(
    rt: &OrtRuntime,
    config: &Config,
    path: &Path,
    label: &str,
    ort_cfg: &OrtRuntimeConfig,
    diagnostics: &mut Vec<String>,
) -> Result<crate::ort_runtime::LoadedSession, TtsError> {
    let loaded = rt.load_default(config, path, ort_cfg)?;
    validate_signature_chain(
        label,
        path,
        &loaded.session,
        &["iy", "iy_emb"],
        &["y", "y_emb", "stop_condition_tensor"],
    )?;
    validate_layers(&loaded.session, label, path)?;
    validate_stage_inputs(&loaded.session, label, path)?;
    diagnostics.extend(prefix_fallbacks(label, &loaded.fallbacks));
    Ok(loaded)
}

fn validate_loop_signature(path: &Path, session: &Session) -> Result<(), TtsError> {
    validate_signature_chain(
        "t2s_stage_decoder_loop",
        path,
        session,
        &["loop_max_steps", "loop_cond_init", "iy", "iy_emb"],
        &["y_out", "y_emb_out"],
    )?;
    validate_stage_inputs(session, "t2s_stage_decoder_loop", path)?;
    for layer in 0..KV_LAYER_COUNT {
        for name in [
            format!("present_k_layer_{layer}_out"),
            format!("present_v_layer_{layer}_out"),
        ] {
            if !session.outputs().iter().any(|o| o.name() == name) {
                return Err(TtsError::model_load(
                    "t2s_stage_decoder_loop",
                    format!("model '{}' is missing KV output '{name}'", path.display()),
                ));
            }
        }
    }
    Ok(())
}

fn validate_vocoder_signature(path: &Path, session: &Session) -> Result<(), TtsError> {
    validate_signature_chain("vits", path, session, &["text_seq", "pred_semantic"], &[])?;
    let has_ge = session.inputs().iter().any(|i| i.name() == "ge")
        && session.inputs().iter().any(|i| i.name() == "ge_advanced");
    let has_ref_audio = session.inputs().iter().any(|i| i.name() == "ref_audio");
    if !has_ge && !has_ref_audio {
        let actual: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        return Err(TtsError::model_load(
            "vits",
            format!(
                "vocoder '{}' accepts neither (ge, ge_advanced) nor ref_audio; inputs: {actual:?}",
                path.display()
            ),
        ));
    }
    Ok(())
}

/// Compute the minimum expected token count using language-aware multipliers
/// (port of `InferenceEngineV1.CalculateMinExpectedTokens`).
pub fn calculate_min_expected_tokens(
    text_len: usize,
    language_tags: Option<&[PhoneLanguage]>,
    options: &TtsOptions,
) -> usize {
    let zh = options.min_token_multiplier_chinese.unwrap_or(2.1) as f64;
    let ja = options.min_token_multiplier_japanese.unwrap_or(2.0) as f64;
    let en = options.min_token_multiplier_english.unwrap_or(1.3) as f64;
    let other = options.min_token_multiplier_other.unwrap_or(0.5) as f64;

    let Some(tags) = language_tags.filter(|t| !t.is_empty()) else {
        return ((text_len as f64) * zh) as usize;
    };
    let mut expected = 0.0f64;
    for i in 0..text_len {
        let lang = tags.get(i).copied().unwrap_or(PhoneLanguage::Chinese);
        expected += match lang {
            PhoneLanguage::Chinese => zh,
            PhoneLanguage::Japanese => ja,
            PhoneLanguage::English => en,
            PhoneLanguage::Other => other,
        };
    }
    expected as usize
}

fn max_min_expected(expected: usize) -> usize {
    expected.max(8)
}

/// Result of a T2S encoder pass shared by full and streaming decoding.
struct EncoderOutput {
    x: Vec<f32>,
    x_shape: Vec<i64>,
    prompts: Vec<i64>,
    prompts_shape: Vec<i64>,
}

/// First-stage decoder output held as owned buffers so the stage loop can feed
/// them back as inputs without cloning the session outputs each step.
struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    k_shape: Vec<i64>,
    v_shape: Vec<i64>,
}

/// Stage decoder step output.
struct StageStep {
    y: Vec<i64>,
    y_shape: Vec<i64>,
    y_emb: Vec<f32>,
    y_emb_shape: Vec<i64>,
    stop: bool,
    kv: KvCache,
}

impl V1Models {
    fn run_t2s_encoder(
        &self,
        text_ids: &[i64],
        text_bert: &[f32],
        ref_ids: &[i64],
        ref_bert: &[f32],
        ssl_content: &[f32],
    ) -> Result<EncoderOutput, TtsError> {
        let ref_len = ref_ids.len();
        let text_len = text_ids.len();
        let ssl_len = ssl_content.len() / 768;
        if ref_len == 0 || text_len == 0 {
            return Err(TtsError::inference(
                "T2S encoder requires non-empty reference and text sequences",
            ));
        }
        if ssl_content.is_empty() || !ssl_content.len().is_multiple_of(768) {
            return Err(TtsError::inference(format!(
                "SSL feature length {} is invalid; must be a non-zero multiple of 768",
                ssl_content.len()
            )));
        }
        if ref_bert.len() != ref_len * 1024 {
            return Err(TtsError::inference(format!(
                "ref_bert length {} does not match ref_seq length {} * 1024",
                ref_bert.len(),
                ref_len
            )));
        }
        if text_bert.len() != text_len * 1024 {
            return Err(TtsError::inference(format!(
                "text_bert length {} does not match text_seq length {} * 1024",
                text_bert.len(),
                text_len
            )));
        }

        let ref_seq_t = tensor_i64(ref_ids.to_vec(), [1usize, ref_len])?;
        let text_seq_t = tensor_i64(text_ids.to_vec(), [1usize, text_len])?;
        let ref_bert_t = tensor_f32(ref_bert.to_vec(), [ref_len, 1024usize])?;
        let text_bert_t = tensor_f32(text_bert.to_vec(), [text_len, 1024usize])?;
        let ssl_t = tensor_f32(ssl_content.to_vec(), [1usize, 768usize, ssl_len])?;

        let (x, x_shape, prompts, prompts_shape) = self.t2s.encoder.with_session(|s| {
            let outputs = s
                .run(ort::inputs![
                    "ref_seq" => ref_seq_t,
                    "text_seq" => text_seq_t,
                    "ref_bert" => ref_bert_t,
                    "text_bert" => text_bert_t,
                    "ssl_content" => ssl_t,
                ])
                .map_err(|e| ort_infer_err("T2S encoder run", e))?;
            let x_val = outputs
                .get("x")
                .ok_or_else(|| TtsError::inference("T2S encoder output 'x' missing"))?;
            let (x_shape, x_data) = x_val
                .try_extract_tensor::<f32>()
                .map_err(|e| ort_infer_err("extract T2S encoder x", e))?;
            let x_shape_vec: Vec<i64> = x_shape.iter().copied().collect();
            let x = x_data.to_vec();
            let p_val = outputs
                .get("prompts")
                .ok_or_else(|| TtsError::inference("T2S encoder output 'prompts' missing"))?;
            let (p_shape, p_data) = p_val
                .try_extract_tensor::<i64>()
                .map_err(|e| ort_infer_err("extract T2S encoder prompts", e))?;
            let p_shape_vec: Vec<i64> = p_shape.iter().copied().collect();
            let prompts = p_data.to_vec();
            Ok((x, x_shape_vec, prompts, p_shape_vec))
        })?;

        check_shape("t2s_encoder x", &x_shape, &[Some(1), None, Some(512)])?;
        check_shape("t2s_encoder prompts", &prompts_shape, &[Some(1), None])?;
        if prompts.is_empty() {
            return Err(TtsError::inference(
                "T2S encoder returned an empty prompts sequence",
            ));
        }
        Ok(EncoderOutput {
            x,
            x_shape,
            prompts,
            prompts_shape,
        })
    }

    fn run_first_stage(&self, enc: &EncoderOutput) -> Result<FirstStageOutput, TtsError> {
        let x_t = tensor_f32(
            enc.x.clone(),
            enc.x_shape.iter().map(|v| *v as usize).collect::<Vec<_>>(),
        )?;
        let p_t = tensor_i64(
            enc.prompts.clone(),
            enc.prompts_shape
                .iter()
                .map(|v| *v as usize)
                .collect::<Vec<_>>(),
        )?;

        self.t2s.first_stage.with_session(|s| {
            let outputs = s
                .run(ort::inputs!["x" => x_t, "prompts" => p_t])
                .map_err(|e| ort_infer_err("first stage decoder run", e))?;

            let y_val = outputs
                .get("y")
                .ok_or_else(|| TtsError::inference("first stage decoder output 'y' missing"))?;
            let (y_shape, y_data) = y_val
                .try_extract_tensor::<i64>()
                .map_err(|e| ort_infer_err("extract first stage y", e))?;
            let y_shape: Vec<i64> = y_shape.iter().copied().collect();
            let y = y_data.to_vec();

            let y_emb_val = outputs
                .get("y_emb")
                .ok_or_else(|| TtsError::inference("first stage decoder output 'y_emb' missing"))?;
            let (y_emb_shape, y_emb_data) = y_emb_val
                .try_extract_tensor::<f32>()
                .map_err(|e| ort_infer_err("extract first stage y_emb", e))?;
            let y_emb_shape: Vec<i64> = y_emb_shape.iter().copied().collect();
            let y_emb = y_emb_data.to_vec();

            let mut k_layers = Vec::with_capacity(KV_LAYER_COUNT);
            let mut v_layers = Vec::with_capacity(KV_LAYER_COUNT);
            let mut k_shape = Vec::new();
            let mut v_shape = Vec::new();
            for layer in 0..KV_LAYER_COUNT {
                let k_val = outputs
                    .get(present_k(layer))
                    .ok_or_else(|| TtsError::inference(format!("missing {}", present_k(layer))))?;
                let (ks, kd) = k_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| ort_infer_err("extract first stage present_k", e))?;
                if layer == 0 {
                    k_shape = ks.iter().copied().collect();
                }
                k_layers.push(kd.to_vec());

                let v_val = outputs
                    .get(present_v(layer))
                    .ok_or_else(|| TtsError::inference(format!("missing {}", present_v(layer))))?;
                let (vs, vd) = v_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| ort_infer_err("extract first stage present_v", e))?;
                if layer == 0 {
                    v_shape = vs.iter().copied().collect();
                }
                v_layers.push(vd.to_vec());
            }
            check_shape("first stage y", &y_shape, &[Some(1), None])?;
            check_shape(
                "first stage y_emb",
                &y_emb_shape,
                &[Some(1), None, Some(512)],
            )?;
            if self.t2s.kv_layout == KvLayout::Native {
                check_shape(
                    "first stage present_k (native)",
                    &k_shape,
                    &[Some(1), Some(KV_HEADS as i64), Some(HEAD_DIM as i64), None],
                )?;
                check_shape(
                    "first stage present_v (native)",
                    &v_shape,
                    &[Some(1), Some(KV_HEADS as i64), None, Some(HEAD_DIM as i64)],
                )?;
            } else {
                check_shape(
                    "first stage present_k",
                    &k_shape,
                    &[None, Some(1), Some(512)],
                )?;
                check_shape(
                    "first stage present_v",
                    &v_shape,
                    &[None, Some(1), Some(512)],
                )?;
            }
            Ok((
                y,
                y_shape,
                y_emb,
                y_emb_shape,
                KvCache {
                    k: k_layers,
                    v: v_layers,
                    k_shape,
                    v_shape,
                },
            ))
        })
    }

    fn run_stage_step(
        &self,
        iy: &[i64],
        iy_shape: &[i64],
        iy_emb: &[f32],
        iy_emb_shape: &[i64],
        kv: &KvCache,
    ) -> Result<StageStep, TtsError> {
        let ishape: Vec<usize> = iy_shape.iter().map(|v| *v as usize).collect();
        let eshape: Vec<usize> = iy_emb_shape.iter().map(|v| *v as usize).collect();
        let kshape: Vec<usize> = kv.k_shape.iter().map(|v| *v as usize).collect();
        let vshape: Vec<usize> = kv.v_shape.iter().map(|v| *v as usize).collect();
        let iy_t = tensor_i64_view(iy, ishape)?;
        let iy_emb_t = tensor_f32_view(iy_emb, eshape)?;
        let mut kv_tensors: Vec<(String, ort::value::TensorRef<'_, f32>)> =
            Vec::with_capacity(KV_LAYER_COUNT * 2);
        for layer in 0..KV_LAYER_COUNT {
            kv_tensors.push((
                past_k(layer),
                tensor_f32_view(&kv.k[layer], kshape.clone())?,
            ));
            kv_tensors.push((
                past_v(layer),
                tensor_f32_view(&kv.v[layer], vshape.clone())?,
            ));
        }
        let mut inputs: Vec<(String, ort::session::SessionInputValue<'_>)> =
            Vec::with_capacity(2 + KV_LAYER_COUNT * 2);
        inputs.push((
            "iy".to_string(),
            ort::session::SessionInputValue::from(iy_t),
        ));
        inputs.push((
            "iy_emb".to_string(),
            ort::session::SessionInputValue::from(iy_emb_t),
        ));
        for (name, tensor) in &kv_tensors {
            inputs.push((
                name.clone(),
                ort::session::SessionInputValue::from(tensor.view()),
            ));
        }

        self.t2s.stage.with_session(|s| {
            let outputs = s
                .run(inputs)
                .map_err(|e| ort_infer_err("stage decoder run", e))?;
            let y_val = outputs
                .get("y")
                .ok_or_else(|| TtsError::inference("stage decoder output 'y' missing"))?;
            let (y_shape, y_data) = y_val
                .try_extract_tensor::<i64>()
                .map_err(|e| ort_infer_err("extract stage y", e))?;
            let y_shape: Vec<i64> = y_shape.iter().copied().collect();
            let y = y_data.to_vec();

            let y_emb_val = outputs
                .get("y_emb")
                .ok_or_else(|| TtsError::inference("stage decoder output 'y_emb' missing"))?;
            let (y_emb_shape, y_emb_data) = y_emb_val
                .try_extract_tensor::<f32>()
                .map_err(|e| ort_infer_err("extract stage y_emb", e))?;
            let y_emb_shape: Vec<i64> = y_emb_shape.iter().copied().collect();
            let y_emb = y_emb_data.to_vec();

            let stop_val = outputs.get("stop_condition_tensor").ok_or_else(|| {
                TtsError::inference("stage decoder output 'stop_condition_tensor' missing")
            })?;
            let stop = stop_val
                .try_extract_scalar::<bool>()
                .map_err(|e| ort_infer_err("extract stage stop_condition_tensor", e))?;

            let mut k_layers = Vec::with_capacity(KV_LAYER_COUNT);
            let mut v_layers = Vec::with_capacity(KV_LAYER_COUNT);
            let mut k_shape = Vec::new();
            let mut v_shape = Vec::new();
            for layer in 0..KV_LAYER_COUNT {
                let k_val = outputs
                    .get(present_k(layer))
                    .ok_or_else(|| TtsError::inference(format!("missing {}", present_k(layer))))?;
                let (ks, kd) = k_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| ort_infer_err("extract stage present_k", e))?;
                if layer == 0 {
                    k_shape = ks.iter().copied().collect();
                }
                k_layers.push(kd.to_vec());

                let v_val = outputs
                    .get(present_v(layer))
                    .ok_or_else(|| TtsError::inference(format!("missing {}", present_v(layer))))?;
                let (vs, vd) = v_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| ort_infer_err("extract stage present_v", e))?;
                if layer == 0 {
                    v_shape = vs.iter().copied().collect();
                }
                v_layers.push(vd.to_vec());
            }

            check_shape("stage y", &y_shape, &[Some(1), None])?;
            check_shape("stage y_emb", &y_emb_shape, &[Some(1), None, Some(512)])?;
            if self.t2s.kv_layout == KvLayout::Native {
                check_shape(
                    "stage present_k (native)",
                    &k_shape,
                    &[Some(1), Some(KV_HEADS as i64), Some(HEAD_DIM as i64), None],
                )?;
                check_shape(
                    "stage present_v (native)",
                    &v_shape,
                    &[Some(1), Some(KV_HEADS as i64), None, Some(HEAD_DIM as i64)],
                )?;
            } else {
                check_shape("stage present_k", &k_shape, &[None, Some(1), Some(512)])?;
                check_shape("stage present_v", &v_shape, &[None, Some(1), Some(512)])?;
            }
            Ok(StageStep {
                y,
                y_shape,
                y_emb,
                y_emb_shape,
                stop,
                kv: KvCache {
                    k: k_layers,
                    v: v_layers,
                    k_shape,
                    v_shape,
                },
            })
        })
    }

    fn run_stage_loop(
        &self,
        iy: &[i64],
        iy_shape: &[i64],
        iy_emb: &[f32],
        iy_emb_shape: &[i64],
        kv: &KvCache,
        max_steps: i64,
        include_kv: bool,
    ) -> Result<LoopOutput, TtsError> {
        let loop_session = self
            .t2s
            .stage_loop
            .as_ref()
            .ok_or_else(|| TtsError::inference("loop decoder model is not loaded"))?;
        let steps_t = tensor_i64_scalar(max_steps)?;
        let cond_t = tensor_bool_scalar(true)?;
        let ishape: Vec<usize> = iy_shape.iter().map(|v| *v as usize).collect();
        let eshape: Vec<usize> = iy_emb_shape.iter().map(|v| *v as usize).collect();
        let kshape: Vec<usize> = kv.k_shape.iter().map(|v| *v as usize).collect();
        let vshape: Vec<usize> = kv.v_shape.iter().map(|v| *v as usize).collect();
        let iy_t = tensor_i64_view(iy, ishape)?;
        let iy_emb_t = tensor_f32_view(iy_emb, eshape)?;
        let mut kv_tensors: Vec<(String, ort::value::TensorRef<'_, f32>)> =
            Vec::with_capacity(KV_LAYER_COUNT * 2);
        for layer in 0..KV_LAYER_COUNT {
            kv_tensors.push((
                past_k(layer),
                tensor_f32_view(&kv.k[layer], kshape.clone())?,
            ));
            kv_tensors.push((
                past_v(layer),
                tensor_f32_view(&kv.v[layer], vshape.clone())?,
            ));
        }
        let mut inputs: Vec<(String, ort::session::SessionInputValue<'_>)> =
            Vec::with_capacity(4 + KV_LAYER_COUNT * 2);
        inputs.push((
            "loop_max_steps".to_string(),
            ort::session::SessionInputValue::from(steps_t),
        ));
        inputs.push((
            "loop_cond_init".to_string(),
            ort::session::SessionInputValue::from(cond_t),
        ));
        inputs.push((
            "iy".to_string(),
            ort::session::SessionInputValue::from(iy_t),
        ));
        inputs.push((
            "iy_emb".to_string(),
            ort::session::SessionInputValue::from(iy_emb_t),
        ));
        for (name, tensor) in &kv_tensors {
            inputs.push((
                name.clone(),
                ort::session::SessionInputValue::from(tensor.view()),
            ));
        }

        loop_session.with_session(|s| {
            // The ONNX Loop returns the full 24-layer KV cache, but this is
            // the final decode for the sentence: only the token/hidden outputs
            // are consumed. Selecting just these two outputs avoids copying
            // tens of MiB of dead KV tensors back to the host after every run.
            if include_kv {
                let outputs = s
                    .run(inputs)
                    .map_err(|e| ort_infer_err("loop stage decoder run", e))?;
                let y_val = outputs
                    .get("y_out")
                    .ok_or_else(|| TtsError::inference("loop decoder output 'y_out' missing"))?;
                let (y_shape, y_data) = y_val
                    .try_extract_tensor::<i64>()
                    .map_err(|e| ort_infer_err("extract loop y_out", e))?;
                let y_shape: Vec<i64> = y_shape.iter().copied().collect();
                let y = y_data.to_vec();

                let y_emb_val = outputs.get("y_emb_out").ok_or_else(|| {
                    TtsError::inference("loop decoder output 'y_emb_out' missing")
                })?;
                let (y_emb_shape, y_emb_data) = y_emb_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| ort_infer_err("extract loop y_emb_out", e))?;
                let y_emb_shape: Vec<i64> = y_emb_shape.iter().copied().collect();
                let y_emb = y_emb_data.to_vec();

                check_shape("first stage y", &y_shape, &[Some(1), None])?;
                check_shape(
                    "first stage y_emb",
                    &y_emb_shape,
                    &[Some(1), None, Some(512)],
                )?;
                let mut k_layers = Vec::with_capacity(KV_LAYER_COUNT);
                let mut v_layers = Vec::with_capacity(KV_LAYER_COUNT);
                let mut k_shape = Vec::new();
                let mut v_shape = Vec::new();
                for layer in 0..KV_LAYER_COUNT {
                    let k_name = format!("present_k_layer_{layer}_out");
                    let v_name = format!("present_v_layer_{layer}_out");
                    let k_val = outputs
                        .get(&k_name)
                        .ok_or_else(|| TtsError::inference(format!("missing {k_name}")))?;
                    let (ks, kd) = k_val
                        .try_extract_tensor::<f32>()
                        .map_err(|e| ort_infer_err("extract loop present_k", e))?;
                    if layer == 0 {
                        k_shape = ks.iter().copied().collect();
                    }
                    k_layers.push(kd.to_vec());
                    let v_val = outputs
                        .get(&v_name)
                        .ok_or_else(|| TtsError::inference(format!("missing {v_name}")))?;
                    let (vs, vd) = v_val
                        .try_extract_tensor::<f32>()
                        .map_err(|e| ort_infer_err("extract loop present_v", e))?;
                    if layer == 0 {
                        v_shape = vs.iter().copied().collect();
                    }
                    v_layers.push(vd.to_vec());
                }
                return Ok((
                    y,
                    y_shape,
                    y_emb,
                    y_emb_shape,
                    KvCache {
                        k: k_layers,
                        v: v_layers,
                        k_shape,
                        v_shape,
                    },
                ));
            } else {
                let run_options = ort::session::RunOptions::new()
                    .map_err(|e| ort_infer_err("create loop run options", e))?
                    .with_outputs(
                        ort::session::OutputSelector::no_default()
                            .with("y_out")
                            .with("y_emb_out"),
                    );
                let outputs = s
                    .run_with_options(inputs, &run_options)
                    .map_err(|e| ort_infer_err("loop stage decoder run", e))?;
                let y_val = outputs
                    .get("y_out")
                    .ok_or_else(|| TtsError::inference("loop decoder output 'y_out' missing"))?;
                let (y_shape, y_data) = y_val
                    .try_extract_tensor::<i64>()
                    .map_err(|e| ort_infer_err("extract loop y_out", e))?;
                let y_shape: Vec<i64> = y_shape.iter().copied().collect();
                let y = y_data.to_vec();
                let y_emb_val = outputs.get("y_emb_out").ok_or_else(|| {
                    TtsError::inference("loop decoder output 'y_emb_out' missing")
                })?;
                let (y_emb_shape, y_emb_data) = y_emb_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| ort_infer_err("extract loop y_emb_out", e))?;
                let y_emb_shape: Vec<i64> = y_emb_shape.iter().copied().collect();
                let y_emb = y_emb_data.to_vec();
                check_shape("first stage y", &y_shape, &[Some(1), None])?;
                check_shape(
                    "first stage y_emb",
                    &y_emb_shape,
                    &[Some(1), None, Some(512)],
                )?;
                Ok((
                    y,
                    y_shape,
                    y_emb,
                    y_emb_shape,
                    KvCache {
                        k: Vec::new(),
                        v: Vec::new(),
                        k_shape: Vec::new(),
                        v_shape: Vec::new(),
                    },
                ))
            }
        })
    }

    /// Full-sentence T2S decoding (port of `RunT2S`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_t2s(
        &self,
        text_ids: &[i64],
        text_bert: &[f32],
        ref_ids: &[i64],
        ref_bert: &[f32],
        ssl_content: &[f32],
        language_tags: Option<&[PhoneLanguage]>,
        options: &TtsOptions,
    ) -> Result<Vec<i64>, TtsError> {
        let enc = self.run_t2s_encoder(text_ids, text_bert, ref_ids, ref_bert, ssl_content)?;
        self.decode_from_encoder(&enc, text_ids.len(), language_tags, options)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_from_encoder(
        &self,
        enc: &EncoderOutput,
        text_len: usize,
        language_tags: Option<&[PhoneLanguage]>,
        options: &TtsOptions,
    ) -> Result<Vec<i64>, TtsError> {
        let min_expected = max_min_expected(calculate_min_expected_tokens(
            text_len,
            language_tags,
            options,
        ));
        let max_retries = options.max_retries.unwrap_or(3);
        let mut retry_count: i32 = 0;
        let mut eos_first_token_count = 0usize;
        let mut last_good_tokens: Vec<i64> = Vec::new();
        let mut generated: Vec<i64> = Vec::new();
        let mut success = false;

        while retry_count < max_retries {
            generated.clear();
            let (y, _y_shape, y_emb, y_emb_shape, first_kv) = self.run_first_stage(enc)?;
            let first_token = *y
                .last()
                .ok_or_else(|| TtsError::inference("first stage returned an empty y tensor"))?;
            if first_token >= EOS_TOKEN_ID {
                eos_first_token_count += 1;
                if eos_first_token_count >= MAX_EOS_FIRST_TOKEN_RETRIES {
                    break;
                }
                continue;
            }
            generated.push(first_token);

            let current_y = y;
            let current_y_emb = y_emb;
            let current_y_emb_shape = y_emb_shape;
            let mut kv = first_kv;

            if self.t2s.stage_loop.is_some() {
                let history_len = current_y.len();
                let (final_y, _fs, _femb, _femb_s, new_kv) = self.run_stage_loop(
                    &current_y,
                    &[1, current_y.len() as i64],
                    &current_y_emb,
                    &current_y_emb_shape,
                    &kv,
                    MAX_STAGE_STEPS as i64,
                    false,
                )?;
                if final_y.len() > history_len {
                    generated.extend_from_slice(&final_y[history_len..]);
                }
                kv = new_kv;
                let _ = kv;
            } else {
                let mut iy = current_y;
                let mut iy_shape = vec![1i64, iy.len() as i64];
                let mut iy_emb = current_y_emb;
                let mut iy_emb_shape = current_y_emb_shape;
                for _ in 0..MAX_STAGE_STEPS {
                    let step = self.run_stage_step(&iy, &iy_shape, &iy_emb, &iy_emb_shape, &kv)?;
                    iy = step.y;
                    iy_shape = step.y_shape;
                    iy_emb = step.y_emb;
                    iy_emb_shape = step.y_emb_shape;
                    kv = step.kv;
                    let last = *iy.last().ok_or_else(|| {
                        TtsError::inference("stage decoder returned an empty y tensor")
                    })?;
                    generated.push(last);
                    if step.stop {
                        break;
                    }
                }
            }

            if generated.len() >= min_expected {
                success = true;
                break;
            }
            if generated.len() > last_good_tokens.len() {
                last_good_tokens = generated.clone();
            }
            retry_count += 1;
        }

        if !success {
            if last_good_tokens.is_empty() {
                return Err(TtsError::inference(format!(
                    "T2S inference failed: no valid semantic sequence after {max_retries} retries. Check the model state."
                )));
            }
            generated = last_good_tokens;
        }

        // Strip EOS and everything after it, then zero the last token.
        let eos_index = generated.iter().position(|t| *t >= EOS_TOKEN_ID);
        let mut final_semantic = match eos_index {
            Some(idx) => generated[..idx].to_vec(),
            None => generated,
        };
        if let Some(last) = final_semantic.last_mut() {
            *last = 0;
        }
        Ok(final_semantic)
    }

    /// Streaming T2S decoding (port of `RunT2SStreamingTokens`).
    ///
    /// Calls `on_token_chunk(tokens_so_far, is_final)` whenever the accumulated
    /// token count since the last emission reaches `chunk_size` or EOS is
    /// reached. Calls `on_retry()` at the start of each retry (after the first)
    /// and after an insufficient generation, mirroring the C# behavior.
    #[allow(clippy::too_many_arguments)]
    pub fn run_t2s_streaming_tokens<F, R, C>(
        &self,
        text_ids: &[i64],
        text_bert: &[f32],
        ref_ids: &[i64],
        ref_bert: &[f32],
        ssl_content: &[f32],
        chunk_size: usize,
        mut on_token_chunk: F,
        mut on_retry: R,
        language_tags: Option<&[PhoneLanguage]>,
        options: &TtsOptions,
        cancel_check: &C,
    ) -> Result<(), TtsError>
    where
        F: FnMut(&[i64], bool) -> Result<(), TtsError>,
        R: FnMut(),
        C: Fn() -> bool,
    {
        let enc = self.run_t2s_encoder(text_ids, text_bert, ref_ids, ref_bert, ssl_content)?;
        let min_expected = max_min_expected(calculate_min_expected_tokens(
            text_ids.len(),
            language_tags,
            options,
        ));
        let max_retries = options.max_retries.unwrap_or(3);
        let chunk_size = chunk_size.max(1);
        let mut retry_count: i32 = 0;
        let mut eos_first_token_count = 0usize;
        let mut last_good_tokens: Vec<i64> = Vec::new();
        let mut success = false;

        while retry_count < max_retries {
            if cancel_check() {
                return Err(TtsError::Cancelled);
            }
            if retry_count > 0 {
                on_retry();
            }
            let mut generated: Vec<i64> = Vec::new();
            let mut last_emit_position = 0usize;

            let (y, _y_shape, y_emb, y_emb_shape, first_kv) = self.run_first_stage(&enc)?;
            let first_token = *y
                .last()
                .ok_or_else(|| TtsError::inference("first stage returned an empty y tensor"))?;
            if first_token >= EOS_TOKEN_ID {
                // Sampling noise made the first token EOS: resample without
                // consuming the formal retry budget (matches the C# reference).
                eos_first_token_count += 1;
                if eos_first_token_count >= MAX_EOS_FIRST_TOKEN_RETRIES {
                    return Err(TtsError::inference(format!(
                        "Streaming T2S first token was EOS {eos_first_token_count} times in a row (sampling anomaly). textSeq.Length={}, minExpectedTokens={min_expected}",
                        text_ids.len()
                    )));
                }
                continue;
            }
            generated.push(first_token);

            let mut current_y = y;
            let mut current_y_emb = y_emb;
            let mut current_y_emb_shape = y_emb_shape;
            let mut kv = first_kv;

            if self.t2s.stage_loop.is_some() {
                let mut step_budget = MAX_STAGE_STEPS;
                while step_budget > 0 {
                    if cancel_check() {
                        return Err(TtsError::Cancelled);
                    }
                    let history_len = current_y.len();
                    let trip = (chunk_size.min(step_budget)) as i64;
                    let (new_y, _ny_shape, new_y_emb, new_y_emb_shape, new_kv) = self
                        .run_stage_loop(
                            &current_y,
                            &[1, history_len as i64],
                            &current_y_emb,
                            &current_y_emb_shape,
                            &kv,
                            trip,
                            true,
                        )?;
                    let new_len = new_y.len();
                    if new_len <= history_len {
                        break;
                    }
                    let produced = new_len - history_len;
                    let mut is_eos = false;
                    for tok in &new_y[history_len..] {
                        generated.push(*tok);
                        if *tok >= EOS_TOKEN_ID {
                            is_eos = true;
                        }
                    }
                    step_budget = step_budget.saturating_sub(produced);
                    current_y = new_y;
                    current_y_emb = new_y_emb;
                    current_y_emb_shape = new_y_emb_shape;
                    kv = new_kv;

                    let current_count = generated.len();
                    let should_emit =
                        current_count.saturating_sub(last_emit_position) >= chunk_size;
                    if should_emit || is_eos {
                        let token_len = generated
                            .iter()
                            .position(|t| *t >= EOS_TOKEN_ID)
                            .unwrap_or(generated.len());
                        if token_len > 0 {
                            let mut tokens = generated[..token_len].to_vec();
                            if is_eos {
                                tokens[token_len - 1] = 0;
                            }
                            on_token_chunk(&tokens, is_eos)?;
                            last_emit_position = current_count;
                        }
                    }
                    if is_eos {
                        break;
                    }
                }
            } else {
                let mut iy = current_y;
                let mut iy_shape = vec![1i64, iy.len() as i64];
                let mut iy_emb = current_y_emb;
                let mut iy_emb_shape = current_y_emb_shape;
                for _ in 0..MAX_STAGE_STEPS {
                    if cancel_check() {
                        return Err(TtsError::Cancelled);
                    }
                    let step = self.run_stage_step(&iy, &iy_shape, &iy_emb, &iy_emb_shape, &kv)?;
                    iy = step.y;
                    iy_shape = step.y_shape;
                    iy_emb = step.y_emb;
                    iy_emb_shape = step.y_emb_shape;
                    kv = step.kv;
                    let last = *iy.last().ok_or_else(|| {
                        TtsError::inference("stage decoder returned an empty y tensor")
                    })?;
                    generated.push(last);
                    let current_count = generated.len();
                    let should_emit =
                        current_count.saturating_sub(last_emit_position) >= chunk_size;
                    let is_eos = step.stop || last >= EOS_TOKEN_ID;
                    if should_emit || is_eos {
                        let token_len = generated
                            .iter()
                            .position(|t| *t >= EOS_TOKEN_ID)
                            .unwrap_or(generated.len());
                        if token_len > 0 {
                            let mut tokens = generated[..token_len].to_vec();
                            if is_eos {
                                tokens[token_len - 1] = 0;
                            }
                            on_token_chunk(&tokens, is_eos)?;
                            last_emit_position = current_count;
                        }
                    }
                    if is_eos {
                        break;
                    }
                }
            }

            if generated.len() >= min_expected {
                success = true;
                break;
            }
            retry_count += 1;
            if generated.len() > last_good_tokens.len() {
                last_good_tokens = generated.clone();
            }
            on_retry();
        }

        if !success {
            if last_good_tokens.is_empty() {
                return Err(TtsError::inference(format!(
                    "Streaming T2S inference failed: expected token count ({min_expected}) not reached after {max_retries} retries"
                )));
            }
            let eos_idx = last_good_tokens
                .iter()
                .position(|t| *t >= EOS_TOKEN_ID)
                .unwrap_or(last_good_tokens.len());
            let mut fallback = last_good_tokens[..eos_idx].to_vec();
            if fallback.is_empty() {
                return Err(TtsError::inference(format!(
                    "Streaming T2S inference failed: expected token count ({min_expected}) not reached after {max_retries} retries"
                )));
            }
            if let Some(last) = fallback.last_mut() {
                *last = 0;
            }
            on_token_chunk(&fallback, true)?;
        }
        Ok(())
    }

    /// Run the VITS vocoder (port of `RunVocoder`).
    ///
    /// `speed` stretches the semantic tokens before decoding; `ge` /
    /// `ge_advanced` come from the prompt encoder and are used when the model
    /// supports them; otherwise `ref_audio_32k` is passed via `ref_audio`.
    pub fn run_vocoder(
        &self,
        text_ids: &[i64],
        pred_semantic: &[i64],
        ref_audio_32k: &[f32],
        ge: Option<&[f32]>,
        ge_advanced: Option<&[f32]>,
        speed: f32,
    ) -> Result<Vec<f32>, TtsError> {
        let stretched = crate::audio::stretch_semantic_tokens(pred_semantic, speed);
        if stretched.is_empty() {
            return Ok(Vec::new());
        }
        let text_t = tensor_i64(text_ids.to_vec(), [1usize, text_ids.len()])?;
        let sem_t = tensor_i64(stretched.clone(), [1usize, 1, stretched.len()])?;

        let mut inputs: Vec<(String, ort::session::SessionInputValue<'_>)> = Vec::new();
        inputs.push((
            "text_seq".to_string(),
            ort::session::SessionInputValue::from(text_t),
        ));
        inputs.push((
            "pred_semantic".to_string(),
            ort::session::SessionInputValue::from(sem_t),
        ));
        let mut extra: Vec<(String, Tensor<f32>)> = Vec::new();
        if self.vocoder.uses_ge && ge.is_some() && ge_advanced.is_some() {
            let (Some(ge_v), Some(gea_v)) = (ge, ge_advanced) else {
                unreachable!("ge and ge_advanced checked above")
            };
            if ge_v.len() != 1024 || gea_v.len() != 512 {
                return Err(TtsError::inference(format!(
                    "prompt embedding dimensions are invalid: ge={} (expected 1024), ge_advanced={} (expected 512)",
                    ge_v.len(),
                    gea_v.len()
                )));
            }
            extra.push((
                "ge".to_string(),
                tensor_f32(ge_v.to_vec(), [1usize, 1024, 1])?,
            ));
            extra.push((
                "ge_advanced".to_string(),
                tensor_f32(gea_v.to_vec(), [1usize, 512, 1])?,
            ));
        } else {
            if ref_audio_32k.is_empty() {
                return Err(TtsError::inference(
                    "vocoder requires either ge/ge_advanced prompt embeddings or non-empty reference audio",
                ));
            }
            extra.push((
                "ref_audio".to_string(),
                tensor_f32(ref_audio_32k.to_vec(), [1usize, ref_audio_32k.len()])?,
            ));
        }
        for (name, tensor) in &extra {
            inputs.push((
                name.clone(),
                ort::session::SessionInputValue::from(tensor.view()),
            ));
        }

        self.vocoder.session.with_session(|s| {
            let outputs = s.run(inputs).map_err(|e| ort_infer_err("vocoder run", e))?;
            let val = outputs
                .values()
                .next()
                .ok_or_else(|| TtsError::inference("vocoder returned no outputs"))?;
            let (_shape, data) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| ort_infer_err("extract vocoder audio", e))?;
            Ok(data.to_vec())
        })
    }

    /// HuBERT content features, returned as `[1, 768, T]` flattened
    /// (port of `GetHubertContent`).
    pub fn hubert_content(&self, audio_16k: &[f32]) -> Result<Vec<f32>, TtsError> {
        if audio_16k.is_empty() {
            return Err(TtsError::inference(
                "HuBERT input audio is empty; reference audio could not be read",
            ));
        }
        let input_t = tensor_f32(audio_16k.to_vec(), [1usize, audio_16k.len()])?;
        let input_name = self.hubert.input_name;
        self.hubert.session.with_session(|s| {
            let outputs = s
                .run(ort::inputs![input_name => input_t])
                .map_err(|e| ort_infer_err("HuBERT run", e))?;
            let val = outputs
                .values()
                .next()
                .ok_or_else(|| TtsError::inference("HuBERT returned no outputs"))?;
            let (shape, data) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| ort_infer_err("extract HuBERT features", e))?;
            let dims: Vec<i64> = shape.iter().copied().collect();
            if dims.len() != 3 || dims[0] != 1 {
                return Err(TtsError::inference(format!(
                    "unexpected HuBERT output shape {dims:?}; expected [1, 768, T] or [1, T, 768]"
                )));
            }
            let dim1 = dims[1] as usize;
            let dim2 = dims[2] as usize;
            if dim1 == 768 {
                return Ok(data.to_vec());
            }
            if dim2 != 768 {
                return Err(TtsError::inference(format!(
                    "unexpected HuBERT output shape {dims:?}; expected a 768-wide feature dimension"
                )));
            }
            let t = dim1;
            let mut transposed = vec![0.0f32; t * 768];
            for ti in 0..t {
                for c in 0..768 {
                    transposed[c * t + ti] = data[ti * 768 + c];
                }
            }
            Ok(transposed)
        })
    }

    /// Speaker embedding from 16 kHz audio (port of `GetSpeakerEmbedding`).
    pub fn speaker_embedding(&self, audio_16k: &[f32]) -> Result<Vec<f32>, TtsError> {
        if audio_16k.is_empty() {
            return Err(TtsError::inference(
                "speaker encoder input audio is empty; reference audio could not be read",
            ));
        }
        let input_t = tensor_f32(audio_16k.to_vec(), [1usize, audio_16k.len()])?;
        self.speaker_encoder.session.with_session(|s| {
            let outputs = s
                .run(ort::inputs!["waveform" => input_t])
                .map_err(|e| ort_infer_err("speaker encoder run", e))?;
            let val = outputs
                .values()
                .next()
                .ok_or_else(|| TtsError::inference("speaker encoder returned no outputs"))?;
            let (shape, data) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| ort_infer_err("extract speaker embedding", e))?;
            let dims: Vec<i64> = shape.iter().copied().collect();
            check_shape("speaker_encoder embedding", &dims, &[Some(1), Some(20480)])?;
            Ok(data.to_vec())
        })
    }

    /// Prompt embedding `(ge, ge_advanced)` from 32 kHz reference audio and an
    /// (optionally emotion-injected) speaker embedding.
    pub fn prompt_embedding(
        &self,
        audio_32k: &[f32],
        sv_emb: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), TtsError> {
        let prompt = self.prompt_encoder.as_ref().ok_or_else(|| {
            TtsError::model_load(
                "prompt_encoder",
                "Prompt Encoder not loaded (prompt_encoder.onnx missing from the voice model directory)",
            )
        })?;
        if audio_32k.is_empty() {
            return Err(TtsError::inference(
                "prompt encoder reference audio is empty",
            ));
        }
        if sv_emb.is_empty() {
            return Err(TtsError::inference(
                "prompt encoder speaker embedding is empty",
            ));
        }
        let audio_t = tensor_f32(audio_32k.to_vec(), [1usize, audio_32k.len()])?;
        let sv_t = tensor_f32(sv_emb.to_vec(), [1usize, sv_emb.len()])?;
        prompt.session.with_session(|s| {
            let outputs = s
                .run(ort::inputs!["ref_audio" => audio_t, "sv_emb" => sv_t])
                .map_err(|e| ort_infer_err("prompt encoder run", e))?;
            let ge_val = outputs
                .get("ge")
                .or_else(|| {
                    if outputs.len() >= 1 {
                        Some(&outputs[0])
                    } else {
                        None
                    }
                })
                .ok_or_else(|| TtsError::inference("prompt encoder output 'ge' missing"))?;
            let gea_val = outputs
                .get("ge_advanced")
                .or_else(|| {
                    if outputs.len() >= 2 {
                        Some(&outputs[1])
                    } else {
                        None
                    }
                })
                .ok_or_else(|| {
                    TtsError::inference("prompt encoder output 'ge_advanced' missing")
                })?;
            let (ge_shape, ge_data) = ge_val
                .try_extract_tensor::<f32>()
                .map_err(|e| ort_infer_err("extract prompt ge", e))?;
            let ge_dims: Vec<i64> = ge_shape.iter().copied().collect();
            let (gea_shape, gea_data) = gea_val
                .try_extract_tensor::<f32>()
                .map_err(|e| ort_infer_err("extract prompt ge_advanced", e))?;
            let gea_dims: Vec<i64> = gea_shape.iter().copied().collect();
            check_shape("prompt_encoder ge", &ge_dims, &[None, Some(1024), Some(1)])?;
            check_shape(
                "prompt_encoder ge_advanced",
                &gea_dims,
                &[None, Some(512), Some(1)],
            )?;
            Ok((ge_data.to_vec(), gea_data.to_vec()))
        })
    }
    /// Run the BERT/RoBERTa feature model (`RobertaFeatureExtractor.Extract`).
    ///
    /// The shipped model outputs float16 `phone_features` with shape
    /// `[rows, hidden]`; float32 outputs are accepted as well.
    pub fn run_bert(
        &self,
        input_ids: ort::value::Tensor<i64>,
        attention_mask: ort::value::Tensor<i64>,
        repeats: ort::value::Tensor<i64>,
        model_path: &Path,
    ) -> Result<soltts_frontend::bert::BertOutput, TtsError> {
        let bert = self.bert.as_ref().ok_or_else(|| {
            TtsError::model_load(
                "roberta",
                format!(
                    "BERT model is not loaded ('{}' missing)",
                    model_path.display()
                ),
            )
        })?;
        bert.session.with_session(|s| {
            let outputs = s
                .run(ort::inputs![
                    "input_ids" => input_ids,
                    "attention_mask" => attention_mask,
                    "repeats" => repeats,
                ])
                .map_err(|e| ort_infer_err("BERT run", e))?;
            let val = outputs
                .values()
                .next()
                .ok_or_else(|| TtsError::inference("BERT returned no outputs"))?;
            if let Ok((shape, data_f16)) = val.try_extract_tensor::<half::f16>() {
                let dims: Vec<i64> = shape.iter().copied().collect();
                if dims.len() < 2 {
                    return Err(TtsError::inference(format!(
                        "BERT output shape {dims:?} has fewer than 2 dimensions"
                    )));
                }
                let rows = dims[dims.len() - 2] as usize;
                let hidden = dims[dims.len() - 1] as usize;
                let flat: Vec<f32> = data_f16.iter().map(|v| v.to_f32()).collect();
                return soltts_frontend::bert::BertOutput::new(rows, hidden, flat);
            }
            let (shape, data_f32) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| ort_infer_err("extract BERT features (f16/f32)", e))?;
            let dims: Vec<i64> = shape.iter().copied().collect();
            if dims.len() < 2 {
                return Err(TtsError::inference(format!(
                    "BERT output shape {dims:?} has fewer than 2 dimensions"
                )));
            }
            let rows = dims[dims.len() - 2] as usize;
            let hidden = dims[dims.len() - 1] as usize;
            soltts_frontend::bert::BertOutput::new(rows, hidden, data_f32.to_vec())
        })
    }
}
