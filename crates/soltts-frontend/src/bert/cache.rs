//! Thread-safe FIFO BERT feature cache ported from `BertFeatureCache.cs`.
//!
//! Key includes `word2ph` so different alignments never collide. Cached values
//! are shared read-only via `Arc`.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::BertOutput;

/// FIFO feature cache.
pub struct BertFeatureCache {
    capacity: usize,
    inner: Mutex<CacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
}

struct CacheInner {
    map: HashMap<String, Arc<BertOutput>>,
    order: VecDeque<String>,
}

impl BertFeatureCache {
    /// Create a cache with the given capacity (clamped to at least 1).
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            inner: Mutex::new(CacheInner {
                map: HashMap::with_capacity(capacity),
                order: VecDeque::with_capacity(capacity),
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Default 256-entry cache, matching the legacy default.
    pub fn default_capacity() -> Self {
        Self::new(256)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Build a cache key from text and alignment.
    pub fn make_key(text: &str, word2ph: &[i32]) -> String {
        let mut key = String::with_capacity(text.len() + word2ph.len() * 3 + 2);
        key.push_str(text);
        key.push('\u{0001}');
        for (i, v) in word2ph.iter().enumerate() {
            if i > 0 {
                key.push('\u{0002}');
            }
            key.push_str(&v.to_string());
        }
        key
    }

    /// Look up a cached feature matrix; increments hit/miss counters.
    pub fn try_get(&self, key: &str) -> Option<Arc<BertOutput>> {
        let inner = self.inner.lock().ok()?;
        if let Some(value) = inner.map.get(key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(Arc::clone(value))
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Insert a value, evicting the oldest key when at capacity.
    pub fn set(&self, key: String, value: Arc<BertOutput>) {
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(_) => return,
        };
        if inner.map.contains_key(&key) {
            return;
        }
        if inner.map.len() >= self.capacity {
            while let Some(oldest) = inner.order.pop_front() {
                if inner.map.remove(&oldest).is_some() {
                    break;
                }
            }
        }
        inner.map.insert(key.clone(), value);
        inner.order.push_back(key);
    }

    /// Clear all entries.
    pub fn clear(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.map.clear();
            inner.order.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn output(v: f32) -> Arc<BertOutput> {
        Arc::new(BertOutput {
            rows: 1,
            hidden: 1,
            data: vec![v],
        })
    }

    #[test]
    fn fifo_eviction_and_key_includes_alignment() {
        let cache = BertFeatureCache::new(2);
        let k1 = BertFeatureCache::make_key("你", &[2]);
        let k2 = BertFeatureCache::make_key("你", &[3]);
        assert_ne!(k1, k2);
        cache.set(k1.clone(), output(1.0));
        cache.set(k2.clone(), output(2.0));
        assert_eq!(cache.try_get(&k1).unwrap().data, vec![1.0]);
        assert_eq!(cache.hits(), 1);
        cache.set("third".to_string(), output(3.0));
        assert!(cache.try_get(&k1).is_none());
        assert!(cache.try_get(&k2).is_some());
    }
}
