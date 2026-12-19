//! Cross-platform Ctrl+C handling without extra runtime dependencies.
//!
//! A tiny platform handler flips an atomic flag; a monitor thread converts the
//! flag into cancellation of the active [`CancellationToken`] and notifies idle
//! waiters through a watch channel. This keeps the signal/console handler
//! minimal (atomic store only) and lets async code cancel synthesis promptly.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use soltts_contract::CancellationToken;
use tokio::sync::watch;

struct InterruptState {
    flag: AtomicBool,
    current: Mutex<Option<CancellationToken>>,
    events: watch::Sender<u64>,
}

static STATE: OnceLock<Arc<InterruptState>> = OnceLock::new();
static INSTALLED: OnceLock<()> = OnceLock::new();

fn state() -> &'static Arc<InterruptState> {
    STATE.get_or_init(|| {
        let (events, _) = watch::channel(0u64);
        Arc::new(InterruptState {
            flag: AtomicBool::new(false),
            current: Mutex::new(None),
            events,
        })
    })
}

fn raise_flag() {
    if let Some(state) = STATE.get() {
        state.flag.store(true, Ordering::SeqCst);
    }
}

#[cfg(windows)]
mod platform {
    use super::raise_flag;

    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;

    unsafe extern "system" fn handler(ctrl_type: u32) -> i32 {
        match ctrl_type {
            CTRL_C_EVENT | CTRL_BREAK_EVENT => {
                raise_flag();
                1
            }
            _ => 0,
        }
    }

    pub fn install() {
        unsafe {
            SetConsoleCtrlHandler(Some(handler), 1);
        }
    }
}

#[cfg(unix)]
mod platform {
    use super::raise_flag;

    const SIGINT: i32 = 2;

    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }

    extern "C" fn handler(_sig: i32) {
        raise_flag();
    }

    pub fn install() {
        unsafe {
            signal(SIGINT, handler);
        }
    }
}

#[cfg(not(any(windows, unix)))]
mod platform {
    pub fn install() {}
}

/// Handle to the global interrupt state for one CLI session.
pub struct Interrupt {
    events: watch::Receiver<u64>,
}

impl Interrupt {
    /// Install the platform handler and start the monitor thread (once).
    pub fn install() -> Self {
        let state = state();
        INSTALLED.get_or_init(|| {
            platform::install();
            let monitor_state = Arc::clone(state);
            let _ = std::thread::Builder::new()
                .name("soltts-cli-interrupt".to_string())
                .spawn(move || loop {
                    std::thread::sleep(Duration::from_millis(20));
                    if monitor_state.flag.swap(false, Ordering::SeqCst) {
                        if let Ok(current) = monitor_state.current.lock() {
                            if let Some(token) = current.as_ref() {
                                token.cancel();
                            }
                        }
                        let next = *monitor_state.events.borrow() + 1;
                        let _ = monitor_state.events.send(next);
                    }
                });
        });
        Self {
            events: state.events.subscribe(),
        }
    }

    /// Register the cancellation token that Ctrl+C should cancel.
    pub fn register(&self, token: &CancellationToken) {
        if let Ok(mut current) = state().current.lock() {
            *current = Some(token.clone());
        }
    }

    /// Clear the active token (after an operation completes).
    pub fn clear(&self) {
        if let Ok(mut current) = state().current.lock() {
            *current = None;
        }
    }

    /// Wait for a Ctrl+C event while no synthesis is running.
    pub async fn wait_idle_event(&mut self) {
        // Consume any stale notification first.
        let _ = self.events.borrow_and_update();
        let _ = self.events.changed().await;
    }

    /// Discard pending notifications (called before prompting again).
    pub fn drain_events(&mut self) {
        let _ = self.events.borrow_and_update();
    }
}
