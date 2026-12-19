//! English neural G2P ported from `EnglishNeuralG2P.cs`.
//!
//! Loads the GRU encoder-decoder weights from `checkpoint20.npz` (a ZIP of
//! NPY arrays) and runs the same greedy decode loop. Weights are small (~3.3 MB)
//! and process-local, so no external runtime is required.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use soltts_contract::TtsError;

use crate::util::require_file;

const GRAPHEMES: &[&str] = &[
    "<pad>", "<unk>", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n",
    "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
];

const PHONEMES: &[&str] = &[
    "<pad>", "<unk>", "<s>", "</s>", "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2",
    "AO0", "AO1", "AO2", "AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH", "EH0",
    "EH1", "EH2", "ER0", "ER1", "ER2", "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2",
    "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG", "OW0", "OW1", "OW2", "OY0", "OY1", "OY2",
    "P", "R", "S", "SH", "T", "TH", "UH0", "UH1", "UH2", "UW", "UW0", "UW1", "UW2", "V", "W", "Y",
    "Z", "ZH",
];

/// Interface for neural G2P models; allows callers to inject a different
/// implementation while English G2P owns only the query logic.
pub trait NeuralG2p: Send + Sync {
    /// Predict ARPAbet phonemes for an OOV word.
    fn predict(&self, word: &str) -> Result<Vec<String>, TtsError>;
}

#[derive(Clone, Debug)]
struct NpyArray {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl NpyArray {
    fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    fn cols(&self) -> usize {
        self.shape.get(1).copied().unwrap_or(self.data.len())
    }
}

/// Pure-Rust port of `EnglishNeuralG2P`.
pub struct EnglishNeuralG2p {
    g2idx: std::collections::HashMap<char, usize>,
    unk_idx: usize,
    eos_idx: usize,
    idx2p: Vec<String>,
    sos_idx: usize,
    eos_ph_idx: usize,
    enc_emb: NpyArray,
    enc_w_ih: NpyArray,
    enc_w_hh: NpyArray,
    enc_b_ih: NpyArray,
    enc_b_hh: NpyArray,
    dec_emb: NpyArray,
    dec_w_ih: NpyArray,
    dec_w_hh: NpyArray,
    dec_b_ih: NpyArray,
    dec_b_hh: NpyArray,
    fc_w: NpyArray,
    fc_b: NpyArray,
}

impl EnglishNeuralG2p {
    /// Load weights from `npz_path`.
    pub fn load(npz_path: &Path) -> Result<Self, TtsError> {
        require_file(npz_path, "English neural G2P model")?;
        let file = File::open(npz_path).map_err(|e| TtsError::io_at(npz_path, e))?;
        let mut archive = zip::ZipArchive::new(file).map_err(|e| {
            TtsError::model_load(
                "English neural G2P",
                format!("failed to open NPZ '{}': {e}", npz_path.display()),
            )
        })?;

        let load_npy =
            |archive: &mut zip::ZipArchive<File>, name: &str| -> Result<NpyArray, TtsError> {
                let mut entry = archive.by_name(name).map_err(|e| {
                    TtsError::model_load(
                        "English neural G2P",
                        format!("missing NPZ entry '{name}': {e}"),
                    )
                })?;
                let mut bytes = Vec::new();
                entry.read_to_end(&mut bytes).map_err(|e| {
                    TtsError::model_load(
                        "English neural G2P",
                        format!("failed to read NPZ entry '{name}': {e}"),
                    )
                })?;
                parse_npy(&bytes, name)
            };

        let enc_emb = load_npy(&mut archive, "enc_emb.npy")?;
        let enc_w_ih = load_npy(&mut archive, "enc_w_ih.npy")?;
        let enc_w_hh = load_npy(&mut archive, "enc_w_hh.npy")?;
        let enc_b_ih = load_npy(&mut archive, "enc_b_ih.npy")?;
        let enc_b_hh = load_npy(&mut archive, "enc_b_hh.npy")?;
        let dec_emb = load_npy(&mut archive, "dec_emb.npy")?;
        let dec_w_ih = load_npy(&mut archive, "dec_w_ih.npy")?;
        let dec_w_hh = load_npy(&mut archive, "dec_w_hh.npy")?;
        let dec_b_ih = load_npy(&mut archive, "dec_b_ih.npy")?;
        let dec_b_hh = load_npy(&mut archive, "dec_b_hh.npy")?;
        let fc_w = load_npy(&mut archive, "fc_w.npy")?;
        let fc_b = load_npy(&mut archive, "fc_b.npy")?;

        let mut g2idx = std::collections::HashMap::new();
        for (i, g) in GRAPHEMES.iter().enumerate() {
            let mut chars = g.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                g2idx.insert(c, i);
            }
        }
        let unk_idx = GRAPHEMES.iter().position(|g| *g == "<unk>").unwrap_or(0);
        let eos_idx = GRAPHEMES.iter().position(|g| *g == "</s>").unwrap_or(0);
        let sos_idx = PHONEMES.iter().position(|p| *p == "<s>").unwrap_or(0);
        let eos_ph_idx = PHONEMES.iter().position(|p| *p == "</s>").unwrap_or(0);

        // Shape sanity checks so malformed weights fail loudly at load time.
        check_matrix("enc_emb", &enc_emb)?;
        check_matrix("enc_w_ih", &enc_w_ih)?;
        check_matrix("enc_w_hh", &enc_w_hh)?;
        check_matrix("dec_emb", &dec_emb)?;
        check_matrix("dec_w_ih", &dec_w_ih)?;
        check_matrix("dec_w_hh", &dec_w_hh)?;
        check_matrix("fc_w", &fc_w)?;
        check_vector("enc_b_ih", &enc_b_ih)?;
        check_vector("enc_b_hh", &enc_b_hh)?;
        check_vector("dec_b_ih", &dec_b_ih)?;
        check_vector("dec_b_hh", &dec_b_hh)?;
        check_vector("fc_b", &fc_b)?;

        Ok(Self {
            g2idx,
            unk_idx,
            eos_idx,
            idx2p: PHONEMES.iter().map(|s| s.to_string()).collect(),
            sos_idx,
            eos_ph_idx,
            enc_emb,
            enc_w_ih,
            enc_w_hh,
            enc_b_ih,
            enc_b_hh,
            dec_emb,
            dec_w_ih,
            dec_w_hh,
            dec_b_ih,
            dec_b_hh,
            fc_w,
            fc_b,
        })
    }

    fn encode(&self, word: &str) -> Result<Vec<Vec<f32>>, TtsError> {
        let mut indices = Vec::new();
        for c in word.to_lowercase().chars() {
            indices.push(self.g2idx.get(&c).copied().unwrap_or(self.unk_idx));
        }
        indices.push(self.eos_idx);
        let emb_dim = self.enc_emb.cols();
        if emb_dim == 0 || self.enc_emb.data.len() < self.enc_emb.rows() * emb_dim {
            return Err(TtsError::inference(
                "neural G2P encoder embedding is malformed",
            ));
        }
        let mut seq = Vec::with_capacity(indices.len());
        for idx in indices {
            if idx >= self.enc_emb.rows() {
                return Err(TtsError::inference(format!(
                    "neural G2P grapheme index {idx} out of range"
                )));
            }
            let start = idx * emb_dim;
            seq.push(self.enc_emb.data[start..start + emb_dim].to_vec());
        }
        Ok(seq)
    }

    fn predict_impl(&self, word: &str) -> Result<Vec<String>, TtsError> {
        let seq = self.encode(word)?;
        let hidden_size = self.enc_w_hh.cols();
        let mut h = vec![0.0f32; hidden_size];
        for xt in &seq {
            h = gru_cell(
                xt,
                &h,
                &self.enc_w_ih,
                &self.enc_w_hh,
                &self.enc_b_ih.data,
                &self.enc_b_hh.data,
            )?;
        }

        let mut preds: Vec<usize> = Vec::new();
        let dec_emb_dim = self.dec_emb.cols();
        if self.sos_idx >= self.dec_emb.rows() {
            return Err(TtsError::inference(
                "neural G2P decoder embedding is malformed",
            ));
        }
        let mut dec = self.dec_emb.data
            [self.sos_idx * dec_emb_dim..(self.sos_idx + 1) * dec_emb_dim]
            .to_vec();
        let dec_hidden = self.dec_w_hh.cols();

        for _step in 0..20 {
            h = gru_cell(
                &dec,
                &h,
                &self.dec_w_ih,
                &self.dec_w_hh,
                &self.dec_b_ih.data,
                &self.dec_b_hh.data,
            )?;
            // Ensure the hidden vector length matches decoder expectations.
            if h.len() != dec_hidden {
                return Err(TtsError::inference(
                    "neural G2P decoder hidden size mismatch",
                ));
            }
            let logits = linear(&h, &self.fc_w, &self.fc_b.data)?;
            let mut pred_idx = 0usize;
            let mut max_val = f32::MIN;
            for (i, v) in logits.iter().enumerate() {
                if *v > max_val {
                    max_val = *v;
                    pred_idx = i;
                }
            }
            if pred_idx == self.eos_ph_idx {
                break;
            }
            preds.push(pred_idx);
            if pred_idx >= self.dec_emb.rows() {
                return Err(TtsError::inference(format!(
                    "neural G2P phoneme index {pred_idx} out of embedding range"
                )));
            }
            dec = self.dec_emb.data[pred_idx * dec_emb_dim..(pred_idx + 1) * dec_emb_dim].to_vec();
        }

        Ok(preds
            .into_iter()
            .map(|idx| {
                self.idx2p
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| "<unk>".to_string())
            })
            .collect())
    }
}

impl NeuralG2p for EnglishNeuralG2p {
    fn predict(&self, word: &str) -> Result<Vec<String>, TtsError> {
        self.predict_impl(word)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-(x as f64)).exp() as f32)
}

fn linear(x: &[f32], w: &NpyArray, b: &[f32]) -> Result<Vec<f32>, TtsError> {
    if w.shape.len() != 2 {
        return Err(TtsError::inference("neural G2P weight matrix is not 2-D"));
    }
    let out_dim = w.shape[0];
    let in_dim = w.shape[1];
    if x.len() != in_dim || b.len() != out_dim {
        return Err(TtsError::inference(format!(
            "neural G2P linear mismatch: x={}, w=({out_dim},{in_dim}), b={}",
            x.len(),
            b.len()
        )));
    }
    let mut out = vec![0.0f32; out_dim];
    for j in 0..out_dim {
        let row = &w.data[j * in_dim..(j + 1) * in_dim];
        let mut sum = b[j];
        for k in 0..in_dim {
            sum += x[k] * row[k];
        }
        out[j] = sum;
    }
    Ok(out)
}

fn gru_cell(
    x: &[f32],
    h: &[f32],
    w_ih: &NpyArray,
    w_hh: &NpyArray,
    b_ih: &[f32],
    b_hh: &[f32],
) -> Result<Vec<f32>, TtsError> {
    let hidden_size = w_hh.cols();
    if hidden_size == 0 {
        return Err(TtsError::inference("neural G2P GRU hidden size is zero"));
    }
    let rzn_ih = linear(x, w_ih, b_ih)?;
    let rzn_hh = linear(h, w_hh, b_hh)?;
    if rzn_ih.len() < 3 * hidden_size || rzn_hh.len() < 3 * hidden_size {
        return Err(TtsError::inference("neural G2P GRU gate shape mismatch"));
    }
    let mut r = vec![0.0f32; hidden_size];
    let mut z = vec![0.0f32; hidden_size];
    let mut n = vec![0.0f32; hidden_size];
    for i in 0..hidden_size {
        r[i] = sigmoid(rzn_ih[i] + rzn_hh[i]);
        z[i] = sigmoid(rzn_ih[i + hidden_size] + rzn_hh[i + hidden_size]);
    }
    for i in 0..hidden_size {
        let n_input = rzn_ih[i + 2 * hidden_size] + r[i] * rzn_hh[i + 2 * hidden_size];
        n[i] = (n_input as f64).tanh() as f32;
    }
    let mut h_new = vec![0.0f32; hidden_size];
    for i in 0..hidden_size {
        h_new[i] = (1.0 - z[i]) * n[i] + z[i] * h[i];
    }
    Ok(h_new)
}

fn check_matrix(name: &str, arr: &NpyArray) -> Result<(), TtsError> {
    if arr.shape.len() != 2 || arr.shape[0] == 0 || arr.shape[1] == 0 {
        return Err(TtsError::model_load(
            "English neural G2P",
            format!("NPZ entry '{name}' has invalid shape {:?}", arr.shape),
        ));
    }
    if arr.data.len() != arr.shape[0] * arr.shape[1] {
        return Err(TtsError::model_load(
            "English neural G2P",
            format!("NPZ entry '{name}' data size does not match shape"),
        ));
    }
    Ok(())
}

fn check_vector(name: &str, arr: &NpyArray) -> Result<(), TtsError> {
    if arr.shape.len() != 1 || arr.shape[0] == 0 || arr.data.len() != arr.shape[0] {
        return Err(TtsError::model_load(
            "English neural G2P",
            format!(
                "NPZ entry '{name}' has invalid vector shape {:?}",
                arr.shape
            ),
        ));
    }
    Ok(())
}

fn parse_npy(bytes: &[u8], name: &str) -> Result<NpyArray, TtsError> {
    let err = |msg: String| TtsError::model_load("English neural G2P", format!("{name}: {msg}"));
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(err("invalid NPY magic".to_string()));
    }
    let major = bytes[6];
    let (header_len, header_start) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize)
    } else {
        if bytes.len() < 12 {
            return Err(err("truncated NPY header".to_string()));
        }
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12usize,
        )
    };
    let header_end = header_start + header_len;
    if header_end > bytes.len() {
        return Err(err("NPY header length out of bounds".to_string()));
    }
    let header = std::str::from_utf8(&bytes[header_start..header_end])
        .map_err(|e| err(format!("NPY header is not UTF-8: {e}")))?
        .trim();

    let has_f4 = header.contains("'<f4'")
        || header.contains("'f4'")
        || header.contains("'|f4'")
        || header.contains("'=f4'");
    if !has_f4 {
        return Err(err(format!("unsupported NPY dtype in header: {header}")));
    }

    let shape_pos = header
        .find("'shape'")
        .or_else(|| header.find("\"shape\""))
        .ok_or_else(|| err("NPY header has no shape".to_string()))?;
    let open = header[shape_pos..]
        .find('(')
        .map(|p| shape_pos + p)
        .ok_or_else(|| err("NPY shape has no opening paren".to_string()))?;
    let close = header[open..]
        .find(')')
        .map(|p| open + p)
        .ok_or_else(|| err("NPY shape has no closing paren".to_string()))?;
    let shape_body = &header[open + 1..close];
    let mut shape = Vec::new();
    for part in shape_body.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        shape.push(
            t.parse::<usize>()
                .map_err(|e| err(format!("invalid shape dimension '{t}': {e}")))?,
        );
    }
    if shape.is_empty() {
        shape.push(1);
    }
    let total: usize = shape.iter().product();
    let data_start = header_end;
    let needed = total * 4;
    if data_start + needed > bytes.len() {
        return Err(err(format!(
            "NPY data truncated: need {needed} bytes, have {}",
            bytes.len().saturating_sub(data_start)
        )));
    }
    let mut data = Vec::with_capacity(total);
    for i in 0..total {
        let off = data_start + i * 4;
        data.push(f32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
    }
    Ok(NpyArray { shape, data })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn loads_checkpoint_and_predicts() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../resources/shared/g2p/models/checkpoint20.npz");
        let model = EnglishNeuralG2p::load(&path).expect("load checkpoint20.npz");
        let phones = model.predict("soltts").expect("predict");
        assert!(!phones.is_empty());
        assert!(phones.iter().all(|p| !p.is_empty()));
    }
}
