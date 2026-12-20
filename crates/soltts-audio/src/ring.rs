//! Single-producer/single-consumer lock-free ring buffer for audio samples or
//! raw PCM bytes.
//!
//! Thread-safety contract:
//! * Exactly one producer thread may use a [`RingProducer`] handle at a time.
//! * Exactly one consumer thread may use a [`RingConsumer`] handle at a time.
//! * Multiple consumers must be serialized by the caller; one producer and one
//!   consumer may run concurrently.
//!
//! Full/empty behavior:
//! * `push_slice` / `try_push` are non-blocking and `push_slice` never partially
//!   writes: when free capacity is smaller than the incoming slice, the whole
//!   slice is dropped and `0` is returned (matching `LockFreeWaveProvider` /
//!   `sol_ring_write`).
//! * `push_prefix` is the explicit partial-write alternative.
//! * `pop_into` / `try_pop` are non-blocking: they return up to the requested
//!   count, and `0` / `None` when the buffer is empty.
//! * `clear` is intended to be called only while playback is stopped (both
//!   sides quiescent).

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Shared ring storage. Capacity is rounded up to a power of two (at least 2).
struct RingInner<T> {
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
    mask: u64,
    /// Free-running write counter (monotonic, wrapping).
    write_pos: AtomicU64,
    /// Free-running read counter (monotonic, wrapping).
    read_pos: AtomicU64,
}

// Safety: the SPSC discipline is enforced by the public wrapper's ownership
// rules (producer and consumer handles own their respective ends). T must be
// Send to move values across threads.
unsafe impl<T: Send> Send for RingInner<T> {}
unsafe impl<T: Send> Sync for RingInner<T> {}

impl<T> RingInner<T> {
    fn new(capacity: usize) -> Self {
        let cap = capacity.next_power_of_two().max(2);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            slots: slots.into_boxed_slice(),
            mask: (cap - 1) as u64,
            write_pos: AtomicU64::new(0),
            read_pos: AtomicU64::new(0),
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Producer-only view of free capacity.
    #[inline]
    fn free_for_producer(&self) -> u64 {
        let cap = self.capacity() as u64;
        let write = self.write_pos.load(Ordering::Relaxed);
        let read = self.read_pos.load(Ordering::Acquire);
        cap - write.wrapping_sub(read).min(cap)
    }

    /// View of available items (used by the consumer and diagnostics).
    #[inline]
    fn available_for_consumer(&self) -> u64 {
        let cap = self.capacity() as u64;
        let write = self.write_pos.load(Ordering::Acquire);
        let read = self.read_pos.load(Ordering::Acquire);
        write.wrapping_sub(read).min(cap)
    }
}

/// Producer handle for an SPSC ring buffer.
///
/// Only one thread may own/use a given producer handle at a time; the handle is
/// `Send` so it can be moved to the producer thread.
pub struct RingProducer<T> {
    inner: Arc<RingInner<T>>,
}

// Safety: the producer handle is the sole writer.
unsafe impl<T: Send> Send for RingProducer<T> {}

impl<T: Send> RingProducer<T> {
    /// Total ring capacity in elements.
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Number of elements currently readable by the consumer.
    pub fn len(&self) -> usize {
        self.inner.available_for_consumer() as usize
    }

    /// Whether the ring is currently empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Free capacity in elements.
    pub fn free(&self) -> usize {
        self.inner.free_for_producer() as usize
    }

    /// Whether the next write of `count` elements would fit.
    pub fn has_space_for(&self, count: usize) -> bool {
        (count as u64) <= self.inner.free_for_producer()
    }

    /// Push `value` if there is free space. Returns `true` if written, `false`
    /// if the ring is full (the value is not stored).
    pub fn try_push(&mut self, value: T) -> bool {
        if self.inner.free_for_producer() < 1 {
            return false;
        }
        let inner = &*self.inner;
        let write = inner.write_pos.load(Ordering::Relaxed);
        let index = (write & inner.mask) as usize;
        // Safety: this producer exclusively owns `write_pos`, and free capacity
        // guarantees the slot is not concurrently read by the consumer.
        unsafe {
            (*inner.slots[index].get()).write(value);
        }
        inner
            .write_pos
            .store(write.wrapping_add(1), Ordering::Release);
        true
    }

    /// All-or-nothing slice write: writes `src` only if it fits entirely;
    /// returns `0` and drops the whole block when free capacity is insufficient.
    pub fn push_slice(&mut self, src: &[T]) -> usize
    where
        T: Copy,
    {
        if src.is_empty() {
            return 0;
        }
        let inner = &*self.inner;
        if src.len() as u64 > inner.free_for_producer() {
            return 0;
        }
        let write = inner.write_pos.load(Ordering::Relaxed);
        let start = (write & inner.mask) as usize;
        let first = src.len().min(inner.capacity() - start);
        for (offset, &value) in src[..first].iter().enumerate() {
            unsafe {
                (*inner.slots[start + offset].get()).write(value);
            }
        }
        if first < src.len() {
            for (offset, &value) in src[first..].iter().enumerate() {
                unsafe {
                    (*inner.slots[offset].get()).write(value);
                }
            }
        }
        inner
            .write_pos
            .store(write.wrapping_add(src.len() as u64), Ordering::Release);
        src.len()
    }

    /// Push as many elements from `src` as fit, returning the number written.
    ///
    /// Unlike `push_slice`, this writes a prefix instead of dropping the whole
    /// block.
    pub fn push_prefix(&mut self, src: &[T]) -> usize
    where
        T: Copy,
    {
        let free = self.inner.free_for_producer() as usize;
        let count = src.len().min(free);
        if count == 0 {
            return 0;
        }
        let inner = &*self.inner;
        let write = inner.write_pos.load(Ordering::Relaxed);
        let start = (write & inner.mask) as usize;
        let first = count.min(inner.capacity() - start);
        for (offset, &value) in src[..first].iter().enumerate() {
            unsafe {
                (*inner.slots[start + offset].get()).write(value);
            }
        }
        if first < count {
            for (offset, &value) in src[first..count].iter().enumerate() {
                unsafe {
                    (*inner.slots[offset].get()).write(value);
                }
            }
        }
        inner
            .write_pos
            .store(write.wrapping_add(count as u64), Ordering::Release);
        count
    }
}

/// Consumer handle for an SPSC ring buffer.
pub struct RingConsumer<T> {
    inner: Arc<RingInner<T>>,
}

// Safety: the consumer handle is the sole reader.
unsafe impl<T: Send> Send for RingConsumer<T> {}

impl<T: Send> RingConsumer<T> {
    /// Total ring capacity in elements.
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Number of elements currently available to read.
    pub fn len(&self) -> usize {
        self.inner.available_for_consumer() as usize
    }

    /// Whether the ring is currently empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pop one element, returning `None` when empty.
    pub fn try_pop(&mut self) -> Option<T> {
        if self.inner.available_for_consumer() < 1 {
            return None;
        }
        let inner = &*self.inner;
        let read = inner.read_pos.load(Ordering::Relaxed);
        let index = (read & inner.mask) as usize;
        // Safety: the consumer exclusively owns `read_pos`, and available > 0
        // guarantees the producer already published this slot.
        let value = unsafe { (*inner.slots[index].get()).assume_init_read() };
        inner
            .read_pos
            .store(read.wrapping_add(1), Ordering::Release);
        Some(value)
    }

    /// Pop up to `dst.len()` elements into `dst`, returning the number read.
    /// Returns `0` when the ring is empty.
    pub fn pop_into(&mut self, dst: &mut [T]) -> usize {
        let available = self.inner.available_for_consumer() as usize;
        let count = available.min(dst.len());
        if count == 0 {
            return 0;
        }
        let inner = &*self.inner;
        let read = inner.read_pos.load(Ordering::Relaxed);
        let start = (read & inner.mask) as usize;
        let first = count.min(inner.capacity() - start);
        for (offset, slot) in dst[..first].iter_mut().enumerate() {
            *slot = unsafe { (*inner.slots[start + offset].get()).assume_init_read() };
        }
        if first < count {
            for (offset, slot) in dst[first..count].iter_mut().enumerate() {
                *slot = unsafe { (*inner.slots[offset].get()).assume_init_read() };
            }
        }
        inner
            .read_pos
            .store(read.wrapping_add(count as u64), Ordering::Release);
        count
    }
}

impl<T> Drop for RingInner<T> {
    fn drop(&mut self) {
        let available = self.available_for_consumer() as usize;
        if available == 0 {
            return;
        }
        let read = self.read_pos.load(Ordering::Relaxed);
        let start = (read & self.mask) as usize;
        let first = available.min(self.slots.len() - start);
        for slot in &self.slots[start..start + first] {
            unsafe {
                (*slot.get()).assume_init_drop();
            }
        }
        if first < available {
            for slot in &self.slots[..available - first] {
                unsafe {
                    (*slot.get()).assume_init_drop();
                }
            }
        }
    }
}

/// SPSC ring buffer over a sample type `T`.
///
/// Use [`SpscRingBuffer::new`] to create a pair of producer/consumer handles.
pub struct SpscRingBuffer<T> {
    producer: RingProducer<T>,
    consumer: RingConsumer<T>,
}

impl<T: Send> SpscRingBuffer<T> {
    /// Create a ring buffer whose capacity is rounded up to the next power of
    /// two (minimum 2 elements).
    pub fn new(capacity: usize) -> Self {
        let inner = Arc::new(RingInner::new(capacity));
        Self {
            producer: RingProducer {
                inner: Arc::clone(&inner),
            },
            consumer: RingConsumer { inner },
        }
    }

    /// Split into producer and consumer handles for cross-thread use.
    pub fn split(self) -> (RingProducer<T>, RingConsumer<T>) {
        (self.producer, self.consumer)
    }

    /// Access the producer half of this buffer.
    pub fn producer(&mut self) -> &mut RingProducer<T> {
        &mut self.producer
    }

    /// Access the consumer half of this buffer.
    pub fn consumer(&mut self) -> &mut RingConsumer<T> {
        &mut self.consumer
    }

    /// Total capacity in elements.
    pub fn capacity(&self) -> usize {
        self.producer.capacity()
    }

    /// Number of elements currently readable.
    pub fn len(&self) -> usize {
        self.consumer.len()
    }

    /// Whether the buffer is currently empty.
    pub fn is_empty(&self) -> bool {
        self.consumer.is_empty()
    }

    /// Push one element; returns `false` when full.
    pub fn try_push(&mut self, value: T) -> bool {
        self.producer.try_push(value)
    }

    /// Pop one element; returns `None` when empty.
    pub fn try_pop(&mut self) -> Option<T> {
        self.consumer.try_pop()
    }
}

impl<T: Send + Copy> SpscRingBuffer<T> {
    /// All-or-nothing slice write: writes `src` only if it fits entirely;
    /// returns `0` and drops the whole block when free capacity is insufficient.
    ///
    /// Matches the non-blocking overflow contract of `LockFreeWaveProvider`.
    pub fn push_slice(&mut self, src: &[T]) -> usize {
        self.producer.push_slice(src)
    }

    /// Pop up to `dst.len()` elements, returning the number read (`0` when empty).
    pub fn pop_slice(&mut self, dst: &mut [T]) -> usize {
        self.consumer.pop_into(dst)
    }

    /// Alias for [`SpscRingBuffer::pop_slice`] for symmetry with `push_slice`.
    pub fn read(&mut self, dst: &mut [T]) -> usize {
        self.pop_slice(dst)
    }

    /// Alias for [`SpscRingBuffer::push_slice`] for symmetry with `pop_slice`.
    pub fn write(&mut self, src: &[T]) -> usize {
        self.push_slice(src)
    }
}

/// SPSC byte ring buffer matching the managed/native audio ring semantics.
pub type ByteRingBuffer = SpscRingBuffer<u8>;

/// SPSC `f32` sample ring buffer.
pub type SampleRingBuffer = SpscRingBuffer<f32>;

/// Fill `dst` from the ring; if fewer bytes are available and `fill_silence` is
/// true, zero-pad the remainder and return `dst.len()`. Otherwise return the
/// number of bytes actually read.
///
/// Mirrors `LockFreeWaveProvider.Read` with `ReadFully`.
pub fn read_pcm_with_silence(
    consumer: &mut RingConsumer<u8>,
    dst: &mut [u8],
    fill_silence: bool,
) -> (usize, usize) {
    let read = consumer.pop_into(dst);
    if read < dst.len() && fill_silence {
        let padding = dst.len() - read;
        dst[read..].fill(0);
        (dst.len(), padding)
    } else {
        (read, 0)
    }
}
