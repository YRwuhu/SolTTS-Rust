//! Thin adapter over the `soltts-runtime` public engine interface.
//!
//! The CLI deliberately depends only on [`soltts_contract::TtsEngine`] and the
//! runtime crate's public constructor. No runtime internals are used.

use soltts_contract::TtsEngine;

/// Create the runtime's V1 TTS engine.
///
/// Configuration and model loading happen through
/// [`TtsEngine::load`](soltts_contract::TtsEngine::load).
pub fn create_engine() -> Box<dyn TtsEngine> {
    Box::new(soltts_runtime::V1TtsEngine::new())
}
