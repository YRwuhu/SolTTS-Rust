use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use soltts_audio::{read_pcm_with_silence, SpscRingBuffer};

#[test]
fn ring_capacity_rounds_to_power_of_two() {
    let ring = SpscRingBuffer::<u8>::new(100);
    assert_eq!(ring.capacity(), 128);
    let ring = SpscRingBuffer::<u8>::new(1);
    assert_eq!(ring.capacity(), 2);
}

#[test]
fn ring_is_all_or_nothing_on_full_and_returns_zero_when_empty() {
    let mut ring = SpscRingBuffer::<u8>::new(8);
    assert_eq!(ring.len(), 0);
    let mut out = [0u8; 8];
    assert_eq!(ring.pop_slice(&mut out), 0);

    // Exact fit succeeds.
    assert_eq!(ring.push_slice(&[1, 2, 3, 4, 5, 6, 7, 8]), 8);
    assert_eq!(ring.len(), 8);
    // Full: whole block dropped, returns 0, contents unchanged.
    assert_eq!(ring.push_slice(&[9]), 0);
    assert_eq!(ring.len(), 8);

    assert_eq!(ring.pop_slice(&mut out), 8);
    assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(ring.len(), 0);

    // Partial fit with push_slice is rejected whole-block.
    assert_eq!(ring.push_slice(&[1, 2, 3, 4, 5, 6, 7, 8]), 8);
    assert_eq!(ring.pop_slice(&mut out[..5]), 5);
    assert_eq!(ring.len(), 3);
    assert_eq!(ring.push_slice(&[10, 11, 12, 13, 14, 15]), 0); // 6 > 5 free
    assert_eq!(ring.len(), 3);
}

#[test]
fn ring_wraparound_preserves_order() {
    let mut ring = SpscRingBuffer::<u8>::new(8);
    let mut out = [0u8; 8];
    for round in 0..10u8 {
        let payload: Vec<u8> = (0..5)
            .map(|i| round.wrapping_mul(10).wrapping_add(i))
            .collect();
        assert_eq!(ring.push_slice(&payload), 5);
        assert_eq!(ring.pop_slice(&mut out[..5]), 5);
        assert_eq!(&out[..5], &payload[..]);
    }
}

#[test]
fn ring_read_with_silence_padding() {
    let ring = SpscRingBuffer::<u8>::new(8);
    let (_producer, mut consumer) = {
        let mut r = ring;
        r.push_slice(&[1, 2, 3]);
        r.split()
    };
    let mut out = [9u8; 6];
    let (read, padding) = read_pcm_with_silence(&mut consumer, &mut out, true);
    assert_eq!(read, 6);
    assert_eq!(padding, 3);
    assert_eq!(out, [1, 2, 3, 0, 0, 0]);

    let mut out2 = [9u8; 4];
    let (read, padding) = read_pcm_with_silence(&mut consumer, &mut out2, false);
    assert_eq!(read, 0);
    assert_eq!(padding, 0);
    assert_eq!(out2, [9; 4]);
}

#[test]
fn ring_concurrent_spsc_loses_no_bytes() {
    let capacity = 1024usize;
    const CHUNK: usize = 64;
    let chunk = CHUNK;
    let total_chunks = 5000usize;
    let ring = SpscRingBuffer::<u8>::new(capacity);
    let (mut producer, mut consumer) = ring.split();

    let done = Arc::new(AtomicBool::new(false));
    let done_consumer = Arc::clone(&done);

    let consumer_handle = thread::spawn(move || {
        let mut received = Vec::with_capacity(total_chunks * chunk);
        let mut buf = [0u8; CHUNK];
        while received.len() < total_chunks * chunk {
            let n = consumer.pop_into(&mut buf);
            if n > 0 {
                received.extend_from_slice(&buf[..n]);
            } else {
                thread::yield_now();
            }
        }
        done_consumer.store(true, Ordering::Release);
        received
    });

    let mut payload = vec![0u8; chunk];
    for i in 0..total_chunks {
        payload[0] = (i & 0xFF) as u8;
        payload[1] = ((i >> 8) & 0xFF) as u8;
        payload[2] = ((i * 7) & 0xFF) as u8;
        // Spin until space is available; push_prefix would also work but we
        // want to verify the all-or-nothing path under wrap-around pressure.
        loop {
            if producer.has_space_for(chunk) {
                let written = producer.push_prefix(&payload);
                assert_eq!(written, chunk);
                break;
            }
            thread::yield_now();
        }
    }

    let received = consumer_handle.join().unwrap();
    assert_eq!(received.len(), total_chunks * chunk);
    for (i, frame) in received.chunks_exact(chunk).enumerate() {
        assert_eq!(frame[0], (i & 0xFF) as u8);
        assert_eq!(frame[1], ((i >> 8) & 0xFF) as u8);
        assert_eq!(frame[2], ((i * 7) & 0xFF) as u8);
    }
    assert!(done.load(Ordering::Acquire));
}

#[test]
fn ring_drop_cleans_up_pending_items() {
    use std::sync::atomic::AtomicUsize;

    static LIVE: AtomicUsize = AtomicUsize::new(0);
    struct Tracked;
    impl Tracked {
        fn new() -> Self {
            LIVE.fetch_add(1, Ordering::SeqCst);
            Self
        }
    }
    impl Drop for Tracked {
        fn drop(&mut self) {
            LIVE.fetch_sub(1, Ordering::SeqCst);
        }
    }

    let mut ring = SpscRingBuffer::<Tracked>::new(4);
    assert!(ring.try_push(Tracked::new()));
    assert!(ring.try_push(Tracked::new()));
    let first = ring.try_pop();
    assert!(first.is_some());
    drop(first);
    // One item remains in the ring; dropping the ring must drop it.
    drop(ring);
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
}

#[test]
fn ring_timeout_drain_smoke() {
    // Just ensure non-blocking pop returns promptly.
    let mut ring = SpscRingBuffer::<f32>::new(16);
    assert!(ring.try_pop().is_none());
    assert!(ring.try_push(0.5));
    assert_eq!(ring.try_pop(), Some(0.5));
    thread::sleep(Duration::from_millis(1));
}
