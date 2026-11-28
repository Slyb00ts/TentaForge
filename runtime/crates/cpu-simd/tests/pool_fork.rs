// =============================================================================
// File: pool_fork.rs
// Description: Real forks of a process that holds a working pool: in the child a new lease grants the caller alone and a step on an inherited lease completes on the caller alone; a caller that forks from inside its own share of a step gets StepAbandonedByFork in the child instead of waiting forever for helpers that do not exist there.
// Example: cargo test -p tenta-cpu-simd --test pool_fork
// =============================================================================
//
// The crate takes no `libc`, so the test makes its system calls itself (Linux x86_64 only). After
// a raw `fork` of a multi-threaded process the child may inherit locks other threads held (the
// allocator's among them), so the child frees nothing: it uses the pool, leaks it with
// `mem::forget`, and leaves with `exit_group`. The tests take one lock so no other test thread of
// this binary runs while one forks.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux {
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
    use std::sync::{Mutex, mpsc};
    use std::time::Duration;

    use tenta_cpu_simd::WorkerPool;
    use tenta_cpu_simd::pool::{LoadSignal, PoolConfig, StepAbandonedByFork};

    const SYS_FORK: usize = 57;
    const SYS_WAIT4: usize = 61;
    const SYS_KILL: usize = 62;
    const SYS_EXIT_GROUP: usize = 231;
    const SIGKILL: usize = 9;

    static SERIAL: Mutex<()> = Mutex::new(());

    fn syscall4(number: usize, a: usize, b: usize, c: usize, d: usize) -> isize {
        let result: isize;
        // SAFETY: Linux x86_64 system call ABI: number in rax, arguments in rdi, rsi, rdx, r10;
        // result in rax; rcx and r11 clobbered. The calls used here (fork, wait4 with a pointer to
        // a live local `i32` or null, kill, exit_group) touch no memory of this process other
        // than that status word.
        unsafe {
            core::arch::asm!(
                "syscall",
                inlateout("rax") number => result,
                in("rdi") a,
                in("rsi") b,
                in("rdx") c,
                in("r10") d,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        result
    }

    fn exit_child(ok: bool) -> ! {
        syscall4(SYS_EXIT_GROUP, usize::from(!ok), 0, 0, 0);
        unreachable!("exit_group returned");
    }

    /// Waits for `pid` with a deadline; a child that never exits is killed and fails the test.
    fn wait_for_child(pid: isize) {
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let mut status: i32 = 0;
            let waited = syscall4(
                SYS_WAIT4,
                pid.cast_unsigned(),
                std::ptr::from_mut(&mut status).addr(),
                0,
                0,
            );
            let _ = sender.send((waited, status));
        });
        let Ok((waited, status)) = receiver.recv_timeout(Duration::from_secs(30)) else {
            syscall4(SYS_KILL, pid.cast_unsigned(), SIGKILL, 0, 0);
            panic!("the forked child never exited: it waits for a worker it does not have");
        };
        assert_eq!(waited, pid);
        // WIFEXITED with status 0.
        assert_eq!(status, 0, "child status {status:#x}");
    }

    fn pool() -> WorkerPool {
        WorkerPool::new(PoolConfig {
            workers: Some(4),
            load: LoadSignal::Ignore,
            pin_to_domains: false,
            ..PoolConfig::default()
        })
    }

    /// The child's checks: a new lease is the caller alone, and a step on the lease inherited from
    /// the parent runs every task on the caller.
    fn child_checks(pool: &WorkerPool, mut inherited: tenta_cpu_simd::Lease<'_>) -> bool {
        let mut ok = pool.lease(4).participants() == 1;
        let sum = AtomicUsize::new(0);
        inherited.run(100, &|task| {
            sum.fetch_add(task + 1, Ordering::Relaxed);
        });
        ok &= sum.load(Ordering::Relaxed) == 5050;
        std::mem::forget(inherited);
        ok
    }

    #[test]
    fn a_forked_child_uses_the_pool_alone_and_exits() {
        let _serial = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pool = pool();
        let mut lease = pool.lease(3);
        assert!(lease.participants() > 1, "the parent's lease has workers");
        // Warm the workers so the fork meets them running.
        lease.run(64, &|_| {});
        let pid = syscall4(SYS_FORK, 0, 0, 0, 0);
        assert!(pid >= 0, "fork failed: {pid}");
        if pid == 0 {
            let ok = child_checks(&pool, lease);
            std::mem::forget(pool);
            exit_child(ok);
        }
        wait_for_child(pid);
        // The parent's pool still works.
        let count = AtomicUsize::new(0);
        lease.run(64, &|_| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn a_caller_that_forks_inside_its_share_gets_an_abandoned_step_in_the_child() {
        let _serial = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pool = pool();
        let mut lease = pool.lease(3);
        let helpers = lease.participants() - 1;
        assert!(helpers > 0, "the lease has workers");
        let started = AtomicUsize::new(0);
        let release = AtomicBool::new(false);
        let forked = AtomicIsize::new(-1);
        let is_worker = || {
            std::thread::current()
                .name()
                .is_some_and(|name| name.starts_with("tenta-cpu-"))
        };
        let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
            lease.run(helpers + 1, &|_task| {
                if is_worker() {
                    // Every helper is inside its share before the caller forks.
                    started.fetch_add(1, Ordering::SeqCst);
                    while !release.load(Ordering::SeqCst) {
                        std::hint::spin_loop();
                    }
                    return;
                }
                while started.load(Ordering::SeqCst) < helpers {
                    std::hint::spin_loop();
                }
                let pid = syscall4(SYS_FORK, 0, 0, 0, 0);
                forked.store(pid, Ordering::SeqCst);
                if pid != 0 {
                    release.store(true, Ordering::SeqCst);
                }
            });
        }));
        let pid = forked.load(Ordering::SeqCst);
        if pid == 0 {
            // The child: the helpers' shares happened in the parent only.
            let ok = matches!(&outcome, Err(payload) if payload.is::<StepAbandonedByFork>());
            std::mem::forget(outcome);
            std::mem::forget(lease);
            std::mem::forget(pool);
            exit_child(ok);
        }
        assert!(pid > 0, "fork failed: {pid}");
        assert!(outcome.is_ok(), "the parent's step completes");
        wait_for_child(pid);
    }
}
