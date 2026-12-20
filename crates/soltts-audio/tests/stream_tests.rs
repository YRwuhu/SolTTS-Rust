use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use futures_core::Stream;
use soltts_audio::{
    encode_f32le, pump_f32le_stream, write_f32le, write_f32le_async, F32LeEncoder,
    F32LeStreamWriter,
};
use soltts_contract::{AudioChunk, CancellationToken, TtsError, TtsResultOf};
use tokio::io::AsyncWrite;

#[test]
fn encode_f32le_matches_raw_little_endian_layout() {
    let samples = [0.5f32, -0.25, 1.0];
    let bytes = encode_f32le(&samples).unwrap();
    assert_eq!(bytes.len(), 12);
    assert_eq!(&bytes[0..4], &0.5f32.to_le_bytes());
    assert_eq!(&bytes[4..8], &(-0.25f32).to_le_bytes());
    assert_eq!(&bytes[8..12], &1.0f32.to_le_bytes());

    let mut encoder = F32LeEncoder::new();
    assert_eq!(encoder.encode_chunk(&samples).unwrap(), &bytes[..]);
    assert_eq!(encoder.bytes(), &bytes[..]);

    assert!(encode_f32le(&[]).is_err());
    assert!(encode_f32le(&[f32::NAN]).is_err());

    let mut sink = Vec::new();
    let written = write_f32le(&mut sink, &samples).unwrap();
    assert_eq!(written, 12);
    assert_eq!(sink, bytes);
}

#[tokio::test]
async fn async_writer_encodes_chunks_and_counts() {
    let mut sink = Vec::new();
    let cancel = CancellationToken::new();
    let mut writer = F32LeStreamWriter::new(&mut sink);
    let bytes = writer.write_samples(&[0.1, 0.2], &cancel).await.unwrap();
    assert_eq!(bytes, 8);
    let bytes = writer
        .write_chunk(&AudioChunk::new(vec![0.3]), &cancel)
        .await
        .unwrap();
    assert_eq!(bytes, 4);
    writer.flush(&cancel).await.unwrap();
    assert_eq!(writer.samples_written(), 3);
    assert_eq!(writer.bytes_written(), 12);
    let inner = writer.into_inner();
    assert_eq!(inner.len(), 12);
    assert_eq!(&inner[0..4], &0.1f32.to_le_bytes());
}

#[tokio::test]
async fn async_writer_returns_cancelled_when_token_already_cancelled() {
    let mut sink = Vec::new();
    let cancel = CancellationToken::new();
    cancel.cancel();
    let err = write_f32le_async(&mut sink, &[0.5], &cancel)
        .await
        .unwrap_err();
    assert!(err.is_cancelled());
    assert!(sink.is_empty());
}

/// Writer that blocks forever on `write`, to verify cancellation while awaiting I/O.
struct NeverWriter;

impl AsyncWrite for NeverWriter {
    fn poll_write(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        _buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Poll::Pending
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Pending
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Pending
    }
}

#[tokio::test]
async fn async_writer_cancels_while_blocked_on_io() {
    let cancel = CancellationToken::new();
    let mut writer = F32LeStreamWriter::new(NeverWriter);
    let cancel_clone = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(20)).await;
        cancel_clone.cancel();
    });
    let err = tokio::time::timeout(
        Duration::from_secs(2),
        writer.write_samples(&[0.1, 0.2, 0.3], &cancel),
    )
    .await
    .expect("write should cancel promptly")
    .unwrap_err();
    assert!(err.is_cancelled());
}

struct VecStream {
    chunks: Vec<TtsResultOf<AudioChunk>>,
    index: usize,
}

impl Stream for VecStream {
    type Item = TtsResultOf<AudioChunk>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.index >= self.chunks.len() {
            return Poll::Ready(None);
        }
        let index = self.index;
        let item = std::mem::replace(&mut self.chunks[index], Ok(AudioChunk::new(Vec::new())));
        self.index += 1;
        Poll::Ready(Some(item))
    }
}

impl Unpin for VecStream {}

#[tokio::test]
async fn pump_stream_writes_all_chunks_and_propagates_errors() {
    let stream = VecStream {
        chunks: vec![
            Ok(AudioChunk::new(vec![0.1, 0.2])),
            Ok(AudioChunk::new(vec![0.3])),
        ],
        index: 0,
    };
    let cancel = CancellationToken::new();
    let mut sink = Vec::new();
    let samples = pump_f32le_stream(&mut sink, stream, &cancel).await.unwrap();
    assert_eq!(samples, 3);
    assert_eq!(sink.len(), 12);

    let stream = VecStream {
        chunks: vec![
            Ok(AudioChunk::new(vec![0.1])),
            Err(TtsError::inference("boom")),
        ],
        index: 0,
    };
    let mut sink = Vec::new();
    let err = pump_f32le_stream(&mut sink, stream, &cancel)
        .await
        .unwrap_err();
    assert!(matches!(err, TtsError::Inference(_)));

    // Pre-cancelled stream stops immediately.
    cancel.cancel();
    let stream = VecStream {
        chunks: vec![Ok(AudioChunk::new(vec![0.1]))],
        index: 0,
    };
    let mut sink = Vec::new();
    let err = pump_f32le_stream(&mut sink, stream, &cancel)
        .await
        .unwrap_err();
    assert!(err.is_cancelled());
    assert!(sink.is_empty());
}
