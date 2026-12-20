//! Streaming raw `f32le` encoding and cancellable asynchronous writes.
//!
//! The HTTP streaming contract emits mono interleaved little-endian `f32` bytes
//! (`audio/pcm`, `X-Audio-Format: f32le`) with no container header. This module
//! provides chunk encoding compatible with that contract and a writer that
//! observes [`CancellationToken`] before and while awaiting I/O.

use std::io::{self, Write};
use std::pin::Pin;

use futures_core::Stream;
use soltts_contract::{AudioChunk, CancellationToken, SampleFormat, TtsError, TtsResultOf};
use tokio::io::{AsyncWrite, AsyncWriteExt};

use crate::samples::{encode_samples_into, validate_samples};

/// Bytes per sample in the `f32le` wire format.
pub const F32LE_BYTES_PER_SAMPLE: usize = 4;

/// Encode non-empty samples to raw little-endian `f32` bytes.
pub fn encode_f32le(samples: &[f32]) -> TtsResultOf<Vec<u8>> {
    let byte_len = samples
        .len()
        .checked_mul(F32LE_BYTES_PER_SAMPLE)
        .ok_or_else(|| TtsError::validation("f32le output size overflows usize"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(byte_len).map_err(|err| {
        TtsError::validation(format!(
            "failed to allocate {byte_len} bytes for f32le chunk: {err}"
        ))
    })?;
    encode_f32le_into(samples, &mut out)?;
    Ok(out)
}

/// Append raw little-endian `f32` bytes for `samples` to `out`.
///
/// Rejects empty buffers and non-finite samples; `out` is unchanged on error.
pub fn encode_f32le_into(samples: &[f32], out: &mut Vec<u8>) -> TtsResultOf<()> {
    validate_samples(samples)?;
    encode_samples_into(samples, SampleFormat::F32Le, out)
}

/// Reusable `f32le` chunk encoder with an internal scratch buffer.
#[derive(Debug, Default)]
pub struct F32LeEncoder {
    scratch: Vec<u8>,
}

impl F32LeEncoder {
    /// Create an empty encoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Encode `samples` into the internal scratch buffer and return the bytes.
    ///
    /// The returned slice is valid until the next encoder call.
    pub fn encode_chunk(&mut self, samples: &[f32]) -> TtsResultOf<&[u8]> {
        self.scratch.clear();
        encode_f32le_into(samples, &mut self.scratch)?;
        Ok(&self.scratch)
    }

    /// Take ownership of the most recently encoded bytes.
    pub fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.scratch)
    }

    /// Current scratch buffer contents.
    pub fn bytes(&self) -> &[u8] {
        &self.scratch
    }
}

/// Synchronously write one encoded `f32le` chunk to `writer`.
pub fn write_f32le<W: Write>(writer: &mut W, samples: &[f32]) -> TtsResultOf<usize> {
    let bytes = encode_f32le(samples)?;
    writer.write_all(&bytes).map_err(TtsError::io)?;
    Ok(bytes.len())
}

async fn write_all_cancellable<W: AsyncWrite + Unpin>(
    writer: &mut W,
    mut bytes: &[u8],
    cancel: &CancellationToken,
) -> TtsResultOf<()> {
    while !bytes.is_empty() {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let written = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(TtsError::Cancelled),
            result = writer.write(bytes) => result.map_err(TtsError::io)?,
        };
        if written == 0 {
            return Err(TtsError::io(io::Error::new(
                io::ErrorKind::WriteZero,
                "async writer returned 0 bytes while writing f32le audio",
            )));
        }
        bytes = &bytes[written..];
    }
    Ok(())
}

async fn flush_cancellable<W: AsyncWrite + Unpin>(
    writer: &mut W,
    cancel: &CancellationToken,
) -> TtsResultOf<()> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(TtsError::Cancelled),
        result = writer.flush() => result.map_err(TtsError::io),
    }
}

/// Async writer that encodes interleaved `f32` chunks to raw `f32le` and
/// observes a [`CancellationToken`] before and during every write.
#[derive(Debug)]
pub struct F32LeStreamWriter<W> {
    writer: W,
    scratch: Vec<u8>,
    bytes_written: u64,
    samples_written: u64,
}

impl<W> F32LeStreamWriter<W> {
    /// Wrap an async writer.
    pub fn new(writer: W) -> Self {
        Self {
            writer,
            scratch: Vec::new(),
            bytes_written: 0,
            samples_written: 0,
        }
    }

    /// Return the underlying writer.
    pub fn into_inner(self) -> W {
        self.writer
    }

    /// Borrow the underlying writer.
    pub fn inner(&self) -> &W {
        &self.writer
    }

    /// Mutably borrow the underlying writer.
    pub fn inner_mut(&mut self) -> &mut W {
        &mut self.writer
    }

    /// Total bytes successfully written.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Total samples successfully written.
    pub fn samples_written(&self) -> u64 {
        self.samples_written
    }
}

impl<W: AsyncWrite + Unpin> F32LeStreamWriter<W> {
    /// Encode and write one non-empty chunk. Returns the number of bytes
    /// written (always `samples.len() * 4` on success).
    pub async fn write_samples(
        &mut self,
        samples: &[f32],
        cancel: &CancellationToken,
    ) -> TtsResultOf<usize> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        self.scratch.clear();
        encode_f32le_into(samples, &mut self.scratch)?;
        write_all_cancellable(&mut self.writer, &self.scratch, cancel).await?;
        let bytes = self.scratch.len() as u64;
        self.bytes_written = self.bytes_written.saturating_add(bytes);
        self.samples_written = self.samples_written.saturating_add(samples.len() as u64);
        Ok(bytes as usize)
    }

    /// Write an [`AudioChunk`] from a streaming synthesis response.
    pub async fn write_chunk(
        &mut self,
        chunk: &AudioChunk,
        cancel: &CancellationToken,
    ) -> TtsResultOf<usize> {
        self.write_samples(&chunk.samples, cancel).await
    }

    /// Flush the underlying async writer, observing cancellation.
    pub async fn flush(&mut self, cancel: &CancellationToken) -> TtsResultOf<()> {
        flush_cancellable(&mut self.writer, cancel).await
    }

    /// Flush and shut down the underlying async writer.
    pub async fn shutdown(&mut self, cancel: &CancellationToken) -> TtsResultOf<()> {
        flush_cancellable(&mut self.writer, cancel).await?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(TtsError::Cancelled),
            result = self.writer.shutdown() => result.map_err(TtsError::io),
        }
    }
}

/// Convenience: encode and asynchronously write one `f32le` chunk with
/// cancellation support.
pub async fn write_f32le_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    samples: &[f32],
    cancel: &CancellationToken,
) -> TtsResultOf<usize> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    let bytes = encode_f32le(samples)?;
    write_all_cancellable(writer, &bytes, cancel).await?;
    Ok(bytes.len())
}

async fn next_stream_item<S: Stream + Unpin>(stream: &mut S) -> Option<S::Item> {
    std::future::poll_fn(|cx| Pin::new(&mut *stream).poll_next(cx)).await
}

/// Pump a pull-based [`AudioChunk`] stream into `writer` as raw `f32le`,
/// stopping promptly with [`TtsError::Cancelled`] when `cancel` fires or the
/// source stream yields an error.
///
/// Returns the total number of samples written.
pub async fn pump_f32le_stream<W, S>(
    writer: &mut W,
    mut stream: S,
    cancel: &CancellationToken,
) -> TtsResultOf<u64>
where
    W: AsyncWrite + Unpin,
    S: Stream<Item = TtsResultOf<AudioChunk>> + Unpin,
{
    let mut writer = F32LeStreamWriter::new(writer);
    loop {
        let item = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(TtsError::Cancelled),
            item = next_stream_item(&mut stream) => item,
        };
        match item {
            None => break,
            Some(Err(err)) => return Err(err),
            Some(Ok(chunk)) => {
                writer.write_samples(&chunk.samples, cancel).await?;
            }
        }
    }
    writer.flush(cancel).await?;
    Ok(writer.samples_written())
}
