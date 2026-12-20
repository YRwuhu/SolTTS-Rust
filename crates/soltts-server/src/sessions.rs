//! Bounded, concurrency-safe two-step streaming sessions.
//!
//! A session is created by `POST /api/tts/stream/create` and consumed once by
//! `GET /api/tts/stream/{sessionId}`. Sessions are capped in count, expire after
//! a fixed time-to-live, and cancellation is shared through a
//! [`tokio_util`]-style [`soltts_contract::CancellationToken`].

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde::Serialize;
use soltts_contract::{CancellationToken, TtsOptions};

/// Hard cap on concurrently registered sessions.
pub const DEFAULT_MAX_SESSIONS: usize = 64;
/// Completed sessions are retained this long (legacy cleanup window).
pub const DEFAULT_COMPLETED_TTL: Duration = Duration::from_secs(300);
/// Sessions that are never fetched (or never completed) expire after this.
pub const DEFAULT_STALE_TTL: Duration = Duration::from_secs(900);

pub struct Session {
    pub id: String,
    pub text: String,
    pub avatar_id: Option<String>,
    pub reference_id: Option<String>,
    pub options: TtsOptions,
    pub created_at: DateTime<Utc>,
    pub cancel: CancellationToken,
    claimed: AtomicBool,
    completed: AtomicBool,
}

impl Session {
    fn is_claimed(&self) -> bool {
        self.claimed.load(Ordering::SeqCst)
    }

    fn claim(&self) -> bool {
        !self.claimed.swap(true, Ordering::SeqCst)
    }

    pub fn is_completed(&self) -> bool {
        self.completed.load(Ordering::SeqCst)
    }

    pub fn mark_completed(&self) {
        self.completed.store(true, Ordering::SeqCst);
    }
}

#[derive(Clone)]
pub enum ClaimOutcome {
    Ok(Arc<Session>),
    NotFound,
    AlreadyClaimed,
}

impl std::fmt::Debug for ClaimOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClaimOutcome::Ok(session) => write!(f, "Ok(session={})", session.id),
            ClaimOutcome::NotFound => write!(f, "NotFound"),
            ClaimOutcome::AlreadyClaimed => write!(f, "AlreadyClaimed"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CreateOutcome {
    Ok(String),
    TooManySessions(usize),
}

/// Field values needed to create a session.
#[derive(Debug, Clone)]
pub struct NewSession {
    pub text: String,
    pub avatar_id: Option<String>,
    pub reference_id: Option<String>,
    pub options: TtsOptions,
}

/// Row returned by `GET /api/tts/stream/sessions`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionView {
    pub session_id: String,
    pub text: String,
    pub avatar_id: Option<String>,
    pub reference_id: Option<String>,
    pub speed: f32,
    pub created_at: DateTime<Utc>,
    pub is_completed: bool,
    pub age: f64,
}

pub struct SessionManager {
    sessions: Mutex<HashMap<String, Arc<Session>>>,
    max_sessions: usize,
    completed_ttl: Duration,
    stale_ttl: Duration,
}

impl Default for SessionManager {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_SESSIONS,
            DEFAULT_COMPLETED_TTL,
            DEFAULT_STALE_TTL,
        )
    }
}

impl SessionManager {
    pub fn new(max_sessions: usize, completed_ttl: Duration, stale_ttl: Duration) -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
            max_sessions: max_sessions.max(1),
            completed_ttl,
            stale_ttl,
        }
    }

    /// Register a new session. Enforces the hard count bound.
    pub fn create(&self, new: NewSession) -> CreateOutcome {
        let mut map = self
            .sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Opportunistically drop expired sessions before enforcing the bound.
        let now = Utc::now();
        map.retain(|_, session| !self.is_expired(session, now));
        if map.len() >= self.max_sessions {
            return CreateOutcome::TooManySessions(self.max_sessions);
        }
        let id = uuid::Uuid::new_v4().simple().to_string();
        let session = Arc::new(Session {
            id: id.clone(),
            text: new.text,
            avatar_id: new.avatar_id,
            reference_id: new.reference_id,
            options: new.options,
            created_at: now,
            cancel: CancellationToken::new(),
            claimed: AtomicBool::new(false),
            completed: AtomicBool::new(false),
        });
        map.insert(id.clone(), session);
        CreateOutcome::Ok(id)
    }

    /// Atomically claim a session for streaming. A session can be consumed once.
    pub fn claim(&self, id: &str) -> ClaimOutcome {
        let map = self
            .sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(session) = map.get(id) else {
            return ClaimOutcome::NotFound;
        };
        if session.is_claimed() {
            return ClaimOutcome::AlreadyClaimed;
        }
        if !session.claim() {
            return ClaimOutcome::AlreadyClaimed;
        }
        ClaimOutcome::Ok(session.clone())
    }

    /// Look up a session without claiming it (used by DELETE).
    pub fn get(&self, id: &str) -> Option<Arc<Session>> {
        let map = self
            .sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        map.get(id).cloned()
    }

    /// Request cancellation without removing.
    pub fn cancel(&self, id: &str) -> bool {
        let session = {
            let map = self
                .sessions
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            map.get(id).cloned()
        };
        match session {
            Some(session) => {
                session.cancel.cancel();
                true
            }
            None => false,
        }
    }

    /// Cancel (if still present) and remove a session.
    pub fn remove(&self, id: &str) -> Option<Arc<Session>> {
        let session = {
            let mut map = self
                .sessions
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            map.remove(id)
        };
        if let Some(session) = &session {
            session.cancel.cancel();
        }
        session
    }

    pub fn mark_completed(&self, id: &str) {
        let session = {
            let map = self
                .sessions
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            map.get(id).cloned()
        };
        if let Some(session) = session {
            session.mark_completed();
        }
    }

    pub fn list(&self) -> Vec<SessionView> {
        let now = Utc::now();
        let map = self
            .sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut views: Vec<SessionView> = map
            .values()
            .map(|session| SessionView {
                session_id: session.id.clone(),
                text: session.text.clone(),
                avatar_id: session.avatar_id.clone(),
                reference_id: session.reference_id.clone(),
                speed: session.options.speed,
                created_at: session.created_at,
                is_completed: session.is_completed(),
                age: (now - session.created_at).num_milliseconds() as f64 / 1000.0,
            })
            .collect();
        views.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        views
    }

    pub fn len(&self) -> usize {
        let map = self
            .sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remove completed sessions older than `completed_ttl`, cancelled
    /// sessions, and any session older than `stale_ttl`.
    pub fn cleanup(&self, now: DateTime<Utc>) -> usize {
        let mut map = self
            .sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let before = map.len();
        let mut cancelled = Vec::new();
        map.retain(|_, session| {
            let expired = self.is_expired(session, now);
            if expired {
                cancelled.push(session.clone());
            }
            !expired
        });
        drop(map);
        for session in cancelled {
            session.cancel.cancel();
        }
        before - self.len()
    }

    fn is_expired(&self, session: &Session, now: DateTime<Utc>) -> bool {
        let age = now - session.created_at;
        let age = Duration::from_millis(age.num_milliseconds().max(0) as u64);
        if session.cancel.is_cancelled() {
            return true;
        }
        if session.is_completed() && age >= self.completed_ttl {
            return true;
        }
        age >= self.stale_ttl
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> NewSession {
        NewSession {
            text: "hello".to_string(),
            avatar_id: Some("atri".to_string()),
            reference_id: None,
            options: TtsOptions::default(),
        }
    }

    #[test]
    fn create_claim_remove_round_trip() {
        let manager = SessionManager::default();
        let CreateOutcome::Ok(id) = manager.create(sample()) else {
            panic!("expected session");
        };
        assert_eq!(manager.len(), 1);
        match manager.claim(&id) {
            ClaimOutcome::Ok(session) => assert_eq!(session.text, "hello"),
            other => panic!("unexpected claim outcome: {other:?}"),
        }
        assert!(matches!(manager.claim(&id), ClaimOutcome::AlreadyClaimed));
        manager.mark_completed(&id);
        manager.remove(&id);
        assert!(manager.is_empty());
        assert!(matches!(manager.claim(&id), ClaimOutcome::NotFound));
    }

    #[test]
    fn session_count_is_bounded() {
        let manager = SessionManager::new(2, Duration::from_secs(300), Duration::from_secs(900));
        assert!(matches!(manager.create(sample()), CreateOutcome::Ok(_)));
        assert!(matches!(manager.create(sample()), CreateOutcome::Ok(_)));
        assert_eq!(manager.create(sample()), CreateOutcome::TooManySessions(2));
    }

    #[test]
    fn cleanup_removes_completed_sessions_after_ttl() {
        let manager = SessionManager::new(4, Duration::from_secs(30), Duration::from_secs(900));
        let CreateOutcome::Ok(id) = manager.create(sample()) else {
            panic!("expected session");
        };
        manager.mark_completed(&id);
        let future = Utc::now() + chrono::Duration::seconds(60);
        assert_eq!(manager.cleanup(future), 1);
        assert!(manager.is_empty());
    }

    #[test]
    fn cancel_marks_session_expired_for_cleanup() {
        let manager = SessionManager::default();
        let CreateOutcome::Ok(id) = manager.create(sample()) else {
            panic!("expected session");
        };
        assert!(manager.cancel(&id));
        assert_eq!(manager.cleanup(Utc::now()), 1);
        assert!(manager.is_empty());
    }
}
