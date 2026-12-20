//! Optional cross-platform device backend built on CPAL.
//!
//! A dedicated worker thread owns the `cpal::Stream` because CPAL streams are
//! not `Send` on all platforms. The real-time audio callback owns the consumer
//! end of an SPSC ring buffer and fills underruns with silence.

use std::io;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, FromSample, Sample, SampleFormat as CpalSampleFormat, SizedSample};
use soltts_contract::{AudioFormat, SampleFormat, TtsError, TtsResultOf};

use super::{
    validate_pcm_block, wait_until_drained, AudioPlayer, PlaybackConfig, PlaybackState,
    PlayerCommand,
};
use crate::dsp::Resampler;
use crate::ring::{RingConsumer, SpscRingBuffer};

fn backend_error(context: &str, message: impl std::fmt::Display) -> TtsError {
    TtsError::io(io::Error::other(format!(
        "audio playback ({context}): {message}"
    )))
}

struct DeviceInfo {
    name: String,
    sample_rate: u32,
    channels: u16,
}

/// Device-backed player using CPAL.
///
/// The CPAL stream and its callback live on a dedicated worker thread, so this
/// handle is `Send` and can be created on one thread and driven from another.
pub struct CpalPlayer {
    format: AudioFormat,
    device_name: String,
    device_rate: u32,
    device_channels: u16,
    producer: crate::ring::RingProducer<u8>,
    capacity: usize,
    commands: mpsc::Sender<PlayerCommand>,
    worker: Option<JoinHandle<()>>,
    state: PlaybackState,
    device_error: Arc<Mutex<Option<String>>>,
}

impl CpalPlayer {
    /// Open the default output device and build the output stream.
    pub fn open(config: &PlaybackConfig) -> TtsResultOf<Self> {
        config.validate()?;
        let input_format = config.format;
        let ring = SpscRingBuffer::<u8>::new(config.buffer_size_bytes);
        let capacity = ring.capacity();
        let (producer, consumer) = ring.split();

        let (command_tx, command_rx) = mpsc::channel::<PlayerCommand>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<DeviceInfo, TtsError>>();
        let device_error = Arc::new(Mutex::new(None));
        let worker_error = Arc::clone(&device_error);
        let low_latency = config.low_latency;

        let worker = thread::Builder::new()
            .name("soltts-audio-playback".to_string())
            .spawn(move || {
                let stream =
                    match build_device_stream(consumer, input_format, low_latency, worker_error) {
                        Ok((stream, info)) => {
                            if ready_tx.send(Ok(info)).is_err() {
                                return;
                            }
                            stream
                        }
                        Err(err) => {
                            let _ = ready_tx.send(Err(err));
                            return;
                        }
                    };
                while let Ok(command) = command_rx.recv() {
                    match command {
                        PlayerCommand::Play(reply) => {
                            let result = stream.play().map_err(|err| err.to_string());
                            let _ = reply.send(result);
                        }
                        PlayerCommand::Pause(reply) => {
                            let result = stream.pause().map_err(|err| err.to_string());
                            let _ = reply.send(result);
                        }
                        PlayerCommand::Shutdown => break,
                    }
                }
                drop(stream);
            })
            .map_err(|err| backend_error("spawn worker", err))?;

        let info = match ready_rx.recv() {
            Ok(Ok(info)) => info,
            Ok(Err(err)) => {
                let _ = worker.join();
                return Err(err);
            }
            Err(_) => {
                let _ = worker.join();
                return Err(backend_error(
                    "open",
                    "playback worker stopped during startup",
                ));
            }
        };

        Ok(Self {
            format: input_format,
            device_name: info.name,
            device_rate: info.sample_rate,
            device_channels: info.channels,
            producer,
            capacity,
            commands: command_tx,
            worker: Some(worker),
            state: PlaybackState::Stopped,
            device_error,
        })
    }

    /// Name of the opened output device.
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Device sample rate.
    pub fn device_sample_rate(&self) -> u32 {
        self.device_rate
    }

    /// Device channel count.
    pub fn device_channels(&self) -> u16 {
        self.device_channels
    }

    fn send_command(
        &self,
        build: impl FnOnce(mpsc::Sender<Result<(), String>>) -> PlayerCommand,
    ) -> TtsResultOf<()> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.commands
            .send(build(reply_tx))
            .map_err(|_| backend_error("command", "playback worker stopped"))?;
        match reply_rx.recv() {
            Ok(Ok(())) => Ok(()),
            Ok(Err(message)) => Err(backend_error("stream", message)),
            Err(_) => Err(backend_error("command", "playback worker dropped reply")),
        }
    }

    fn check_device_error(&self) -> TtsResultOf<()> {
        let guard = self
            .device_error
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(message) = guard.as_deref() {
            return Err(backend_error("stream callback", message));
        }
        Ok(())
    }
}

impl AudioPlayer for CpalPlayer {
    fn backend_name(&self) -> &'static str {
        "cpal"
    }

    fn format(&self) -> AudioFormat {
        self.format
    }

    fn start(&mut self) -> TtsResultOf<()> {
        self.check_device_error()?;
        self.send_command(PlayerCommand::Play)?;
        self.state = PlaybackState::Playing;
        Ok(())
    }

    fn stop(&mut self) -> TtsResultOf<()> {
        if self.state == PlaybackState::Playing {
            self.send_command(PlayerCommand::Pause)?;
        }
        self.state = PlaybackState::Stopped;
        Ok(())
    }

    fn enqueue(&mut self, pcm_bytes: &[u8]) -> TtsResultOf<usize> {
        self.check_device_error()?;
        validate_pcm_block(pcm_bytes, self.format)?;
        Ok(self.producer.push_slice(pcm_bytes))
    }

    fn buffered_bytes(&self) -> usize {
        self.producer.len()
    }

    fn buffer_capacity_bytes(&self) -> usize {
        self.capacity
    }

    fn is_playing(&self) -> bool {
        self.state == PlaybackState::Playing
    }

    fn wait_drained(&mut self, timeout: Duration) -> bool {
        let producer = &self.producer;
        wait_until_drained(|| producer.len(), timeout)
    }
}

impl Drop for CpalPlayer {
    fn drop(&mut self) {
        let _ = self.commands.send(PlayerCommand::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn build_device_stream(
    consumer: RingConsumer<u8>,
    input_format: AudioFormat,
    low_latency: bool,
    error_slot: Arc<Mutex<Option<String>>>,
) -> TtsResultOf<(cpal::Stream, DeviceInfo)> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| backend_error("open", "no default output device available"))?;
    let name = device.name().unwrap_or_else(|_| "default".to_string());
    let supported = device
        .default_output_config()
        .map_err(|err| backend_error("default_output_config", err))?;

    let device_rate = supported.sample_rate().0;
    let device_channels = supported.channels();
    let cpal_format = supported.sample_format();
    if device_rate == 0 || device_channels == 0 {
        return Err(backend_error(
            "open",
            format!("device reported invalid format: {device_rate} Hz, {device_channels} channels"),
        ));
    }

    let mut stream_config = supported.config();
    if low_latency {
        if let cpal::SupportedBufferSize::Range { min, max } = supported.buffer_size() {
            let target = (*min).max(64).min(*max);
            if target > 0 {
                stream_config.buffer_size = BufferSize::Fixed(target);
            }
        }
    }

    macro_rules! run {
        ($sample:ty) => {
            build_typed_stream::<$sample>(
                &device,
                &stream_config,
                consumer,
                input_format,
                device_rate,
                device_channels,
                error_slot,
            )
        };
    }
    let stream = match cpal_format {
        CpalSampleFormat::I8 => run!(i8),
        CpalSampleFormat::I16 => run!(i16),
        CpalSampleFormat::I32 => run!(i32),
        CpalSampleFormat::I64 => run!(i64),
        CpalSampleFormat::U8 => run!(u8),
        CpalSampleFormat::U16 => run!(u16),
        CpalSampleFormat::U32 => run!(u32),
        CpalSampleFormat::U64 => run!(u64),
        CpalSampleFormat::F32 => run!(f32),
        CpalSampleFormat::F64 => run!(f64),
        other => Err(backend_error(
            "build_stream",
            format!("unsupported device sample format {other}"),
        )),
    }?;

    Ok((
        stream,
        DeviceInfo {
            name,
            sample_rate: device_rate,
            channels: device_channels,
        },
    ))
}

fn build_typed_stream<T>(
    device: &cpal::Device,
    stream_config: &cpal::StreamConfig,
    consumer: RingConsumer<u8>,
    input_format: AudioFormat,
    device_rate: u32,
    device_channels: u16,
    error_slot: Arc<Mutex<Option<String>>>,
) -> TtsResultOf<cpal::Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let mut state = CallbackState::new(consumer, input_format, device_rate, device_channels)?;
    let error_callback_slot = error_slot;
    device
        .build_output_stream::<T, _, _>(
            stream_config,
            move |data: &mut [T], _info: &cpal::OutputCallbackInfo| {
                state.fill(data);
            },
            move |err| {
                if let Ok(mut guard) = error_callback_slot.lock() {
                    *guard = Some(err.to_string());
                }
            },
            None,
        )
        .map_err(|err| backend_error("build_output_stream", err))
}

struct CallbackState {
    consumer: RingConsumer<u8>,
    input_format: AudioFormat,
    input_channels: usize,
    device_channels: usize,
    input_rate: u32,
    device_rate: u32,
    resampler: Option<Resampler>,
    /// Encoded input bytes read from the ring.
    byte_buf: Vec<u8>,
    /// Decoded interleaved input samples.
    decoded: Vec<f32>,
    /// Reusable channel-converted interleaved samples.
    channel_buf: Vec<f32>,
    /// Channel-converted, resampled interleaved device-rate samples.
    pending: Vec<f32>,
    /// Index of the first unread sample in `pending`.
    pending_start: usize,
}

impl CallbackState {
    fn new(
        consumer: RingConsumer<u8>,
        input_format: AudioFormat,
        device_rate: u32,
        device_channels: u16,
    ) -> TtsResultOf<Self> {
        let input_rate = input_format.sample_rate;
        let input_channels = usize::from(input_format.channels);
        let resampler = if input_rate != device_rate {
            Some(Resampler::new(input_rate, device_rate, device_channels)?)
        } else {
            None
        };
        Ok(Self {
            consumer,
            input_format,
            input_channels,
            device_channels: usize::from(device_channels),
            input_rate,
            device_rate,
            resampler,
            byte_buf: Vec::new(),
            decoded: Vec::new(),
            channel_buf: Vec::new(),
            pending: Vec::new(),
            pending_start: 0,
        })
    }

    fn fill<T: Sample + FromSample<f32>>(&mut self, data: &mut [T]) {
        let needed = data.len();
        if needed == 0 {
            return;
        }
        if self.ensure_pending(needed).is_err() {
            for sample in data.iter_mut() {
                *sample = T::from_sample(0.0f32);
            }
            return;
        }
        let available = self.pending.len() - self.pending_start;
        let take = needed.min(available);
        for (out, &value) in data[..take]
            .iter_mut()
            .zip(self.pending[self.pending_start..self.pending_start + take].iter())
        {
            *out = T::from_sample(value);
        }
        for sample in data[take..].iter_mut() {
            *sample = T::from_sample(0.0f32);
        }
        self.pending_start += take;
        if self.pending_start >= self.pending.len() {
            self.pending.clear();
            self.pending_start = 0;
        } else if self.pending_start >= 4096 {
            self.pending.drain(..self.pending_start);
            self.pending_start = 0;
        }
    }

    fn ensure_pending(&mut self, needed_samples: usize) -> Result<(), ()> {
        let frame_bytes = self.input_format.bytes_per_frame();
        if frame_bytes == 0 {
            return Err(());
        }
        // Cap the work performed in a single callback so a long underrun does
        // not stall the real-time thread indefinitely.
        let max_iterations = 64usize;
        let mut iterations = 0usize;
        while self.pending.len() - self.pending_start < needed_samples
            && iterations < max_iterations
        {
            iterations += 1;
            let available = self.consumer.len();
            let readable_frames = available / frame_bytes;
            if readable_frames == 0 {
                break;
            }
            let missing_output_samples = needed_samples - (self.pending.len() - self.pending_start);
            let missing_output_frames = missing_output_samples.div_ceil(self.device_channels);
            let ratio = f64::from(self.input_rate) / f64::from(self.device_rate.max(1));
            let wanted_input_frames =
                ((missing_output_frames as f64 * ratio).ceil() as usize).saturating_add(4);
            let frames_to_read = readable_frames.min(wanted_input_frames.max(64)).min(8192);
            let bytes_to_read = frames_to_read * frame_bytes;

            self.byte_buf.resize(bytes_to_read, 0);
            let read = self.consumer.pop_into(&mut self.byte_buf[..bytes_to_read]);
            if read == 0 {
                break;
            }
            let read = read - (read % frame_bytes);
            if read == 0 {
                break;
            }
            let read_frames = read / frame_bytes;

            self.decoded.clear();
            match self.input_format.sample_format {
                SampleFormat::I16Le => {
                    for chunk in self.byte_buf[..read].chunks_exact(2) {
                        let value = i16::from_le_bytes([chunk[0], chunk[1]]);
                        self.decoded.push(f32::from(value) / 32768.0);
                    }
                }
                SampleFormat::F32Le => {
                    for chunk in self.byte_buf[..read].chunks_exact(4) {
                        let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        self.decoded
                            .push(if value.is_finite() { value } else { 0.0 });
                    }
                }
            }

            // Channel conversion to the device channel count.
            self.channel_buf.clear();
            if self.input_channels == self.device_channels {
                self.channel_buf.extend_from_slice(&self.decoded);
            } else if self.input_channels == 1 {
                self.channel_buf.reserve(read_frames * self.device_channels);
                for &sample in &self.decoded {
                    for _ in 0..self.device_channels {
                        self.channel_buf.push(sample);
                    }
                }
            } else {
                self.channel_buf.reserve(read_frames * self.device_channels);
                for frame in self.decoded.chunks_exact(self.input_channels) {
                    let mut sum = 0.0f32;
                    for &sample in frame {
                        sum += sample;
                    }
                    let mono = sum / self.input_channels as f32;
                    for _ in 0..self.device_channels {
                        self.channel_buf.push(mono);
                    }
                }
            }

            match &mut self.resampler {
                Some(resampler) => {
                    if resampler
                        .push_into(&self.channel_buf, &mut self.pending)
                        .is_err()
                    {
                        return Err(());
                    }
                }
                None => self.pending.extend_from_slice(&self.channel_buf),
            }
        }
        Ok(())
    }
}
