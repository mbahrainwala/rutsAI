//! A "working…" indicator for the gap between sending a message and the
//! model's first token, while a tool runs, and whenever output stalls
//! mid-reply (e.g. while the model writes a tool call, which is not shown).
//!
//! The animation is drawn at the cursor and the cursor is moved back to where
//! it was, so whatever is printed next overwrites it. Call [`Spinner::stop`]
//! before printing anything; drawing and erasing happen under one lock, so the
//! animation thread never writes in the middle of other output.

use std::io::{IsTerminal, Write};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

struct State {
    on: bool,
    /// Something is drawn after the cursor that must be erased.
    drawn: bool,
    quit: bool,
    since: Instant,
    /// How long to wait after `since` before drawing.
    delay: Duration,
    label: &'static str,
}

/// After output stops mid-reply, how long before the spinner comes back.
const IDLE_DELAY: Duration = Duration::from_millis(1500);

pub struct Spinner {
    shared: Arc<(Mutex<State>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl Spinner {
    /// A spinner that starts running. It draws nothing when stdout is not a terminal.
    pub fn start(label: &'static str) -> Self {
        let shared = Arc::new((
            Mutex::new(State {
                on: true,
                drawn: false,
                quit: false,
                since: Instant::now(),
                delay: Duration::ZERO,
                label,
            }),
            Condvar::new(),
        ));
        let thread = std::io::stdout().is_terminal().then(|| {
            let shared = shared.clone();
            std::thread::spawn(move || {
                let (lock, cv) = &*shared;
                let mut frame = 0;
                let mut st = lock.lock().unwrap();
                loop {
                    // Wait a moment first, so a fast reply never flashes the spinner.
                    st = cv.wait_timeout(st, Duration::from_millis(120)).unwrap().0;
                    if st.quit {
                        break;
                    }
                    if !st.on || st.since.elapsed() < st.delay {
                        continue;
                    }
                    let text = format!(
                        " {} {} {:.0}s",
                        FRAMES[frame % FRAMES.len()],
                        st.label,
                        st.since.elapsed().as_secs_f32().floor()
                    );
                    frame += 1;
                    let mut out = std::io::stdout();
                    // Draw, clear any leftovers, then move back to where we started.
                    let _ = write!(
                        out,
                        "\x1b[2m{text}\x1b[0m\x1b[K\x1b[{}D",
                        text.chars().count()
                    );
                    let _ = out.flush();
                    st.drawn = true;
                }
            })
        });
        Spinner { shared, thread }
    }

    /// Show the spinner again (e.g. while a tool runs), timing from now.
    pub fn resume(&self, label: &'static str) {
        let mut st = self.shared.0.lock().unwrap();
        if !st.on {
            st.on = true;
            st.since = Instant::now();
            st.delay = Duration::ZERO;
            st.label = label;
        }
    }

    /// Call after printing output: if nothing more is printed for a moment,
    /// the spinner shows again, so a stall mid-reply does not look like a hang.
    pub fn idle(&self) {
        let mut st = self.shared.0.lock().unwrap();
        st.on = true;
        st.since = Instant::now();
        st.delay = IDLE_DELAY;
        st.label = "working…";
    }

    /// Hide the spinner and erase it, leaving the cursor where it was.
    pub fn stop(&self) {
        let mut st = self.shared.0.lock().unwrap();
        st.on = false;
        if st.drawn {
            let mut out = std::io::stdout();
            let _ = write!(out, "\x1b[K");
            let _ = out.flush();
            st.drawn = false;
        }
    }
}

impl Drop for Spinner {
    fn drop(&mut self) {
        self.stop();
        self.shared.0.lock().unwrap().quit = true;
        self.shared.1.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
