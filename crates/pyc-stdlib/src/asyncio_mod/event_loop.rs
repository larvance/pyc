//! Event loop state, timer heap, and FD readiness registry.

#[allow(unused_imports)]
use super::*;

pub(super) enum ReadyItem {
    PyCallback {
        func: PyVal,
        args: Vec<PyVal>,
        cancelled: Arc<AtomicBool>,
    },
    StepTask(Arc<TaskState>),
    RustFn {
        func: LoopOnceFn,
        cancelled: Arc<AtomicBool>,
    },
}

pub(super) struct TimerEntry {
    pub(super) when: Instant,
    pub(super) seq: u64,
    pub(super) cancelled: Arc<AtomicBool>,
    pub(super) item: ReadyItem,
}

impl PartialEq for TimerEntry {
    fn eq(&self, other: &Self) -> bool {
        self.when == other.when && self.seq == other.seq
    }
}
impl Eq for TimerEntry {}

impl PartialOrd for TimerEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TimerEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap in `BinaryHeap`.
        other
            .when
            .cmp(&self.when)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

#[derive(Clone)]
pub(super) enum FdCallback {
    Py(PyVal, Vec<PyVal>),
    Rust(LoopSharedFn),
}

pub(super) struct LoopData {
    pub(super) closed: bool,
    pub(super) running: bool,
    pub(super) stopping: bool,
    pub(super) ready: VecDeque<ReadyItem>,
    pub(super) timers: BinaryHeap<TimerEntry>,
    pub(super) fd_readers: BTreeMap<i32, FdCallback>,
    pub(super) fd_writers: BTreeMap<i32, FdCallback>,
    pub(super) all_tasks: Vec<Arc<TaskState>>,
    pub(super) next_seq: u64,
}

pub(super) struct LoopState {
    pub(super) epoch: Instant,
    pub(super) reactor: OsReactor,
    pub(super) data: Mutex<LoopData>,
    pub(super) current_task: Mutex<Option<Arc<TaskState>>>,
    pub(super) active_bg_workers: AtomicUsize,
}

pub(super) struct LoopHandle(pub(super) Arc<LoopState>);

impl LoopState {
    pub(super) fn new() -> io::Result<Arc<Self>> {
        let reactor = OsReactor::new()?;
        Ok(Arc::new(Self {
            epoch: Instant::now(),
            reactor,
            data: Mutex::new(LoopData {
                closed: false,
                running: false,
                stopping: false,
                ready: VecDeque::new(),
                timers: BinaryHeap::new(),
                fd_readers: BTreeMap::new(),
                fd_writers: BTreeMap::new(),
                all_tasks: Vec::new(),
                next_seq: 1,
            }),
            current_task: Mutex::new(None),
            active_bg_workers: AtomicUsize::new(0),
        }))
    }

    pub(super) fn time_secs(&self) -> f64 {
        self.epoch.elapsed().as_secs_f64()
    }

    pub(super) fn schedule_ready(&self, item: ReadyItem) {
        if let Ok(mut d) = self.data.lock()
            && !d.closed
        {
            d.ready.push_back(item);
        }
    }

    pub(super) fn schedule_ready_and_wake(&self, item: ReadyItem) {
        self.schedule_ready(item);
        self.reactor.wake();
    }

    pub(super) fn schedule_rust_from_thread<F>(&self, f: F)
    where
        F: FnOnce(&Arc<LoopState>) + Send + 'static,
    {
        self.schedule_ready_and_wake(ReadyItem::RustFn {
            func: Box::new(f),
            cancelled: Arc::new(AtomicBool::new(false)),
        });
    }

    pub(super) fn schedule_timer_item(
        &self,
        when: Instant,
        item: ReadyItem,
        cancelled: Arc<AtomicBool>,
    ) {
        if let Ok(mut d) = self.data.lock() {
            if d.closed {
                return;
            }
            let seq = d.next_seq;
            d.next_seq = d.next_seq.wrapping_add(1);
            d.timers.push(TimerEntry {
                when,
                seq,
                cancelled,
                item,
            });
        }
        self.reactor.wake();
    }

    pub(super) fn schedule_rust_after<F>(&self, delay: Duration, f: F) -> Arc<AtomicBool>
    where
        F: FnOnce(&Arc<LoopState>) + Send + 'static,
    {
        let cancelled = Arc::new(AtomicBool::new(false));
        let when = Instant::now() + delay;
        self.schedule_timer_item(
            when,
            ReadyItem::RustFn {
                func: Box::new(f),
                cancelled: Arc::clone(&cancelled),
            },
            Arc::clone(&cancelled),
        );
        cancelled
    }

    pub(super) fn update_fd_interest(&self, fd: i32, has_r: bool, has_w: bool) {
        let mut mask = 0u32;
        if has_r {
            mask |= EVENT_READ;
        }
        if has_w {
            mask |= EVENT_WRITE;
        }
        let _ = self.reactor.set_interest(fd, mask);
    }

    pub(super) fn set_reader(&self, fd: i32, cb: FdCallback) {
        let has_w = if let Ok(mut d) = self.data.lock() {
            d.fd_readers.insert(fd, cb);
            d.fd_writers.contains_key(&fd)
        } else {
            return;
        };
        self.update_fd_interest(fd, true, has_w);
    }

    pub(super) fn remove_reader(&self, fd: i32) -> bool {
        let (removed, has_w) = if let Ok(mut d) = self.data.lock() {
            let r = d.fd_readers.remove(&fd).is_some();
            (r, d.fd_writers.contains_key(&fd))
        } else {
            return false;
        };
        if removed {
            self.update_fd_interest(fd, false, has_w);
        }
        removed
    }

    pub(super) fn set_writer(&self, fd: i32, cb: FdCallback) {
        let has_r = if let Ok(mut d) = self.data.lock() {
            d.fd_writers.insert(fd, cb);
            d.fd_readers.contains_key(&fd)
        } else {
            return;
        };
        self.update_fd_interest(fd, has_r, true);
    }

    pub(super) fn remove_writer(&self, fd: i32) -> bool {
        let (removed, has_r) = if let Ok(mut d) = self.data.lock() {
            let r = d.fd_writers.remove(&fd).is_some();
            (r, d.fd_readers.contains_key(&fd))
        } else {
            return false;
        };
        if removed {
            self.update_fd_interest(fd, has_r, false);
        }
        removed
    }

    pub(super) fn remove_fd_all(&self, fd: i32) {
        if let Ok(mut d) = self.data.lock() {
            d.fd_readers.remove(&fd);
            d.fd_writers.remove(&fd);
        }
        self.reactor.remove_fd(fd);
    }

    pub(super) fn register_task(&self, task: &Arc<TaskState>) {
        if let Ok(mut d) = self.data.lock() {
            d.all_tasks.retain(|t| !t.future.is_done());
            d.all_tasks.push(Arc::clone(task));
        }
    }

    pub(super) fn pending_tasks(&self) -> Vec<Arc<TaskState>> {
        if let Ok(mut d) = self.data.lock() {
            d.all_tasks.retain(|t| !t.future.is_done());
            d.all_tasks.clone()
        } else {
            Vec::new()
        }
    }

    pub(super) fn get_current_task(&self) -> Option<Arc<TaskState>> {
        self.current_task.lock().ok().and_then(|g| g.clone())
    }

    pub(super) fn close(&self) {
        if let Ok(mut d) = self.data.lock() {
            if d.closed {
                return;
            }
            d.closed = true;
            d.stopping = true;
            let fds: Vec<i32> = d
                .fd_readers
                .keys()
                .chain(d.fd_writers.keys())
                .copied()
                .collect();
            d.fd_readers.clear();
            d.fd_writers.clear();
            d.ready.clear();
            d.timers.clear();
            d.all_tasks.clear();
            drop(d);
            for fd in fds {
                self.reactor.remove_fd(fd);
            }
        }
    }

    /// Runs a single reactor turn: drain due timers -> wait on `OsReactor` (`epoll`/`poll`)
    /// with exact timeout (zero busy-wait) -> fire ready I/O callbacks -> execute one fair batch
    /// of ready callbacks/tasks. Returns `false` if no work remains at all (idle/stopped).
    pub(super) fn run_once(self: &Arc<Self>, wait_if_idle: bool) -> bool {
        let now = Instant::now();
        let timeout_ms: i32 = {
            let Ok(mut d) = self.data.lock() else {
                return false;
            };
            while let Some(top) = d.timers.peek() {
                if top.cancelled.load(AtomicOrdering::Acquire) {
                    let _ = d.timers.pop();
                    continue;
                }
                if top.when <= now {
                    if let Some(entry) = d.timers.pop() {
                        d.ready.push_back(entry.item);
                    }
                } else {
                    break;
                }
            }
            if !d.ready.is_empty() || d.stopping {
                0
            } else if let Some(top) = d.timers.peek() {
                let dur = top.when.saturating_duration_since(now);
                let ms = (dur.as_nanos().saturating_add(999_999) / 1_000_000).clamp(1, 60_000);
                ms as i32
            } else if !d.fd_readers.is_empty()
                || !d.fd_writers.is_empty()
                || self.active_bg_workers.load(AtomicOrdering::Acquire) > 0
            {
                5_000
            } else if wait_if_idle {
                // Nothing scheduled, no FDs, no timers, no background workers.
                return false;
            } else {
                return false;
            }
        };

        // Poll the OS reactor; detach from STW GC while blocked in `epoll_wait`/`poll`!
        let events = {
            let _blk = if timeout_ms > 0 {
                Some(BlockingScope::enter())
            } else {
                None
            };
            self.reactor.wait(timeout_ms).unwrap_or_default()
        };

        // Enqueue triggered FD callbacks.
        if !events.is_empty() {
            let mut to_run: Vec<FdCallback> = Vec::new();
            if let Ok(d) = self.data.lock() {
                for (fd, mask) in events {
                    if (mask & EVENT_READ) != 0
                        && let Some(cb) = d.fd_readers.get(&fd)
                    {
                        to_run.push(cb.clone());
                    }
                    if (mask & EVENT_WRITE) != 0
                        && let Some(cb) = d.fd_writers.get(&fd)
                    {
                        to_run.push(cb.clone());
                    }
                }
            }
            for cb in to_run {
                match cb {
                    FdCallback::Py(func, args) => {
                        self.schedule_ready(ReadyItem::PyCallback {
                            func,
                            args,
                            cancelled: Arc::new(AtomicBool::new(false)),
                        });
                    }
                    FdCallback::Rust(f) => {
                        self.schedule_ready(ReadyItem::RustFn {
                            func: Box::new(move |lp| f(lp)),
                            cancelled: Arc::new(AtomicBool::new(false)),
                        });
                    }
                }
            }
        }

        // Drain any timers that became due during `reactor.wait`.
        let now2 = Instant::now();
        let batch: Vec<ReadyItem> = {
            let Ok(mut d) = self.data.lock() else {
                return false;
            };
            while let Some(top) = d.timers.peek() {
                if top.cancelled.load(AtomicOrdering::Acquire) {
                    let _ = d.timers.pop();
                    continue;
                }
                if top.when <= now2 {
                    if let Some(entry) = d.timers.pop() {
                        d.ready.push_back(entry.item);
                    }
                } else {
                    break;
                }
            }
            let n = d.ready.len();
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                if let Some(item) = d.ready.pop_front() {
                    v.push(item);
                }
            }
            v
        };

        for item in batch {
            match item {
                ReadyItem::PyCallback {
                    func,
                    args,
                    cancelled,
                } => {
                    if !cancelled.load(AtomicOrdering::Acquire) {
                        let _ = ops::call_value(func, &args, &[]);
                        if ops::has_exc() {
                            // Unhandled callback exception does not crash loop turn; clear.
                            ops::clear_exc();
                        }
                    }
                }
                ReadyItem::StepTask(task) => {
                    task.step(self);
                }
                ReadyItem::RustFn { func, cancelled } => {
                    if !cancelled.load(AtomicOrdering::Acquire) {
                        func(self);
                        if ops::has_exc() {
                            ops::clear_exc();
                        }
                    }
                }
            }
        }
        true
    }

    pub(super) fn run_forever(self: &Arc<Self>) -> Result<(), String> {
        {
            let Ok(mut d) = self.data.lock() else {
                return Err("event loop lock poisoned".to_owned());
            };
            if d.closed {
                return Err("Event loop is closed".to_owned());
            }
            if d.running {
                return Err("This event loop is already running".to_owned());
            }
            d.running = true;
            d.stopping = false;
        }
        ACTIVE_LOOPS.with(|st| st.borrow_mut().push(Arc::clone(self)));

        loop {
            let stopping = self.data.lock().ok().map(|d| d.stopping).unwrap_or(true);
            if stopping {
                break;
            }
            if !self.run_once(true) {
                // Idle forever until `stop()` unless nothing can ever wake it; break cleanly.
                let stopping2 = self.data.lock().ok().map(|d| d.stopping).unwrap_or(true);
                if stopping2 {
                    break;
                }
                let _blk = BlockingScope::enter();
                let _ = self.reactor.wait(100);
            }
        }

        ACTIVE_LOOPS.with(|st| {
            let _ = st.borrow_mut().pop();
        });
        if let Ok(mut d) = self.data.lock() {
            d.running = false;
            d.stopping = false;
        }
        Ok(())
    }

    pub(super) fn run_until_complete(self: &Arc<Self>, fut: &Arc<FutureState>) -> PyVal {
        {
            let Ok(mut d) = self.data.lock() else {
                return raise_exc("RuntimeError", "event loop lock poisoned");
            };
            if d.closed {
                return raise_exc("RuntimeError", "Event loop is closed");
            }
            if d.running {
                return raise_exc("RuntimeError", "This event loop is already running");
            }
            d.running = true;
            d.stopping = false;
        }
        ACTIVE_LOOPS.with(|st| st.borrow_mut().push(Arc::clone(self)));

        let mut stopped_early = false;
        while !fut.is_done() {
            let stopping = self.data.lock().ok().map(|d| d.stopping).unwrap_or(true);
            if stopping {
                stopped_early = true;
                break;
            }
            if !self.run_once(true) {
                if !fut.is_done() {
                    stopped_early = true;
                }
                break;
            }
        }

        ACTIVE_LOOPS.with(|st| {
            let _ = st.borrow_mut().pop();
        });
        if let Ok(mut d) = self.data.lock() {
            d.running = false;
            d.stopping = false;
        }

        if stopped_early && !fut.is_done() {
            return raise_exc(
                "RuntimeError",
                "Event loop stopped before Future completed.",
            );
        }
        fut.get_result_or_raise()
    }
}

pub(super) fn current_running_loop() -> Option<Arc<LoopState>> {
    ACTIVE_LOOPS.with(|st| st.borrow().last().cloned())
}

pub(super) fn get_or_create_event_loop() -> Result<Arc<LoopState>, String> {
    if let Some(lp) = current_running_loop() {
        return Ok(lp);
    }
    DEFAULT_LOOP.with(|slot| {
        if let Some(existing) = slot.borrow().as_ref() {
            let is_closed = existing.data.lock().ok().map(|d| d.closed).unwrap_or(true);
            if !is_closed {
                return Ok(Arc::clone(existing));
            }
        }
        let lp = LoopState::new().map_err(|e| format!("failed to initialize event loop: {e}"))?;
        *slot.borrow_mut() = Some(Arc::clone(&lp));
        Ok(lp)
    })
}

pub(super) fn require_running_loop() -> Result<Arc<LoopState>, PyVal> {
    current_running_loop().ok_or_else(|| raise_exc("RuntimeError", "no running event loop"))
}

// =========================================================================
// First-Class `Future` & `Task`
// =========================================================================
