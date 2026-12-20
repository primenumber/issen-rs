#[cfg(test)]
mod test;
use parking_lot::{Condvar, Mutex};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// 常駐するスレッドの集まり。スレッドごとに文脈（T）を1つ持ち、run で全スレッドに同じ処理をさせる。
// 番号 0 の仕事は、run を呼んだスレッドが自分で実行する（常駐するスレッドの番号は 1 から）。
// 呼んだスレッドが眠って待つと、仕事を終えてスピンしている常駐スレッドに CPU を取られて、
// 起きるのが数ミリ秒遅れるため。
//
// 探索のたびにスレッドを作ると、スレッドごとの文脈を作り直す手間がかかるうえ、
// ほかのプロセスで CPU が埋まっているマシンでは、まとめて作ったスレッドが同じ CPU に偏って置かれ、
// スケジューラがならすまでの数十ミリ秒のあいだ遅くなる（25 石空きの局面で 2〜4 割）。
// 作ったスレッドを使い回せば、スレッドは最初の探索のあいだに CPU へ散らばったままになる。

// 仕事（スレッド番号を受け取る関数）へのポインタ。run が、全スレッドが終わるまで戻らないことで寿命を保証する
#[derive(Clone, Copy)]
struct JobPtr(*const (dyn Fn(usize) + Sync));

unsafe impl Send for JobPtr {}

struct PoolState {
    // 仕事の通し番号。run のたびに増える
    seq: u64,
    job: Option<JobPtr>,
    // まだ仕事を終えていないスレッドの数
    remaining: usize,
    shutdown: bool,
    panic: Option<Box<dyn Any + Send>>,
}

struct PoolShared<T> {
    contexts: Vec<Mutex<T>>,
    state: Mutex<PoolState>,
    // state.seq の写し。次の仕事をスピンして待つスレッドが、ロックを取らずに読む
    seq: AtomicU64,
    // state.remaining の写し。run が、常駐スレッドの終わるのをスピンして待つときに読む
    remaining: AtomicUsize,
    job_cv: Condvar,
    done_cv: Condvar,
}

pub(crate) struct WorkerPool<T: Send + 'static> {
    shared: Arc<PoolShared<T>>,
    handles: Vec<JoinHandle<()>>,
    pinned: bool,
}

// 仕事を終えたスレッドが、眠る前に次の仕事をスピンして待つ時間。
// 続けて探索するとき（事前パスと完全読みなど）に、スレッドを起こす遅れを避ける
const SPIN_BEFORE_SLEEP: Duration = Duration::from_millis(2);

// 呼び出したスレッドが使える CPU の集合。固定を解くときに restore_affinity へ渡す
#[cfg(target_os = "linux")]
type Affinity = libc::cpu_set_t;
#[cfg(not(target_os = "linux"))]
type Affinity = ();

// 呼び出したスレッドを、使える CPU のうち index 番目（足りなければ循環）に固定する。
// 戻り値は固定する前に使えた CPU の集合（固定できなければ None）
#[cfg(target_os = "linux")]
fn pin_current_thread(index: usize) -> Option<Affinity> {
    unsafe {
        let mut allowed: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut allowed) != 0 {
            return None;
        }
        let cpus: Vec<usize> = (0..libc::CPU_SETSIZE as usize)
            .filter(|&cpu| libc::CPU_ISSET(cpu, &allowed))
            .collect();
        if cpus.is_empty() {
            return None;
        }
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpus[index % cpus.len()], &mut set);
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            return None;
        }
        Some(allowed)
    }
}

#[cfg(target_os = "linux")]
fn restore_affinity(affinity: &Affinity) {
    unsafe {
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), affinity);
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_current_thread(_index: usize) -> Option<Affinity> {
    None
}

#[cfg(not(target_os = "linux"))]
fn restore_affinity(_affinity: &Affinity) {}

fn worker_loop<T>(shared: &PoolShared<T>, id: usize) {
    let mut last_seq = 0;
    loop {
        let spin_start = Instant::now();
        while shared.seq.load(Ordering::Relaxed) == last_seq && spin_start.elapsed() < SPIN_BEFORE_SLEEP {
            for _ in 0..64 {
                std::hint::spin_loop();
            }
        }
        let job = {
            let mut state = shared.state.lock();
            loop {
                if state.shutdown {
                    return;
                }
                if state.seq != last_seq {
                    last_seq = state.seq;
                    break state.job.unwrap();
                }
                shared.job_cv.wait(&mut state);
            }
        };
        // run は remaining が 0 になるまで戻らないので、ここでは仕事がまだ生きている
        let result = catch_unwind(AssertUnwindSafe(|| (unsafe { &*job.0 })(id + 1)));
        let mut state = shared.state.lock();
        if let Err(payload) = result {
            state.panic.get_or_insert(payload);
        }
        state.remaining -= 1;
        shared.remaining.store(state.remaining, Ordering::Release);
        if state.remaining == 0 {
            shared.done_cv.notify_one();
        }
    }
}

impl<T: Send + 'static> WorkerPool<T> {
    /// 文脈1つにつきスレッドを1つ作る（番号は 1 から）。pin なら、スレッドを番号順に別々の CPU へ固定する
    /// （番号 0 にあたる CPU は、run を呼ぶスレッドのために空けておく）
    pub(crate) fn new(contexts: Vec<T>, pin: bool) -> WorkerPool<T> {
        let shared = Arc::new(PoolShared {
            contexts: contexts.into_iter().map(Mutex::new).collect(),
            state: Mutex::new(PoolState {
                seq: 0,
                job: None,
                remaining: 0,
                shutdown: false,
                panic: None,
            }),
            seq: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            job_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let handles = (0..shared.contexts.len())
            .map(|id| {
                let shared = shared.clone();
                thread::spawn(move || {
                    if pin {
                        let _ = pin_current_thread(id + 1);
                    }
                    worker_loop(&shared, id)
                })
            })
            .collect();
        WorkerPool {
            shared,
            handles,
            pinned: pin,
        }
    }

    /// run が仕事をさせるスレッドの数（run を呼ぶスレッドを含む）
    pub(crate) fn len(&self) -> usize {
        self.shared.contexts.len() + 1
    }

    pub(crate) fn is_pinned(&self) -> bool {
        self.pinned
    }

    /// 各スレッドの文脈に f を適用する（スレッドが仕事をしていないときに、呼び出したスレッドで行う）
    pub(crate) fn for_each_context(&mut self, mut f: impl FnMut(&mut T)) {
        for context in self.shared.contexts.iter() {
            f(&mut context.lock());
        }
    }

    /// 全スレッドで f(スレッド番号, そのスレッドの文脈) を実行し、全部が終わるのを待って、結果を番号順に返す。
    /// 番号 0 は呼び出したスレッドで、文脈には context0 を使う
    pub(crate) fn run<R: Send>(&mut self, context0: &mut T, f: impl Fn(usize, &mut T) -> R + Sync) -> Vec<R> {
        let shared = &*self.shared;
        let workers = shared.contexts.len();
        let results: Vec<Mutex<Option<R>>> = (0..workers).map(|_| Mutex::new(None)).collect();
        let job = |id: usize| {
            let result = f(id, &mut shared.contexts[id - 1].lock());
            *results[id - 1].lock() = Some(result);
        };
        let job_ref: &(dyn Fn(usize) + Sync) = &job;
        // 寿命を消す。下で全スレッドが終わるのを待つので、スレッドが job を使うあいだ job は生きている
        let job_ptr = JobPtr(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(job_ref)
        });
        {
            let mut state = shared.state.lock();
            state.job = Some(job_ptr);
            state.remaining = workers;
            shared.remaining.store(workers, Ordering::Release);
            state.seq += 1;
            shared.seq.store(state.seq, Ordering::Relaxed);
            shared.job_cv.notify_all();
        }
        // 常駐スレッドを固定しているなら、自分も仕事のあいだだけ、空けてある CPU に固定する
        // （固定しないと、固定された常駐スレッドと同じ CPU に置かれて、番号 0 の仕事が遅くなることがある）
        let old_affinity = if self.pinned { pin_current_thread(0) } else { None };
        // 自分がパニックしても、常駐スレッドが job を使い終わるまでは戻らない
        let result0 = catch_unwind(AssertUnwindSafe(|| f(0, context0)));
        // 常駐スレッドはふつうすぐに終わるので、しばらくはスピンして待つ
        let spin_start = Instant::now();
        while shared.remaining.load(Ordering::Acquire) != 0 && spin_start.elapsed() < SPIN_BEFORE_SLEEP {
            for _ in 0..64 {
                std::hint::spin_loop();
            }
        }
        let panic = {
            let mut state = shared.state.lock();
            while state.remaining != 0 {
                shared.done_cv.wait(&mut state);
            }
            state.job = None;
            state.panic.take()
        };
        if let Some(affinity) = &old_affinity {
            restore_affinity(affinity);
        }
        let result0 = match result0 {
            Ok(result) => result,
            Err(payload) => resume_unwind(payload),
        };
        if let Some(payload) = panic {
            resume_unwind(payload);
        }
        let mut all = Vec::with_capacity(workers + 1);
        all.push(result0);
        all.extend(
            results
                .into_iter()
                .map(|result| result.into_inner().unwrap()),
        );
        all
    }
}

impl<T: Send + 'static> Drop for WorkerPool<T> {
    fn drop(&mut self) {
        self.shared.state.lock().shutdown = true;
        self.shared.job_cv.notify_all();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}
