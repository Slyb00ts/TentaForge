//! The queue between the serving threads and the file, and the ends of a process that prints through it.

use super::*;
use std::sync::mpsc;

/// A file that takes nothing until it is let go, and keeps what it took.
#[derive(Clone, Default)]
struct SlowFile(Arc<(Mutex<SlowState>, Condvar)>);

#[derive(Default)]
struct SlowState {
    open: bool,
    refuses: bool,
    waits: bool,
    took: Vec<u8>,
}

impl SlowFile {
    fn change(&self, change: impl FnOnce(&mut SlowState)) {
        change(&mut self.0.0.lock().expect("the file's state"));
        self.0.1.notify_all();
    }

    fn until(&self, reached: impl Fn(&SlowState) -> bool) -> String {
        let state = self.0.0.lock().expect("the file's state");
        let (state, late) = self
            .0
            .1
            .wait_timeout_while(state, Duration::from_secs(20), |state| !reached(state))
            .expect("the file's state");
        assert!(!late.timed_out(), "the file never got there");
        String::from_utf8(state.took.clone()).expect("the lines are text")
    }
}

impl Write for SlowFile {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let mut state = self.0.0.lock().expect("the file's state");
        state.waits = true;
        self.0.1.notify_all();
        let mut state = self
            .0
            .1
            .wait_while(state, |state| !state.open)
            .expect("the file's state");
        state.waits = false;
        let answer = if state.refuses {
            Err(std::io::Error::other("the disk is full"))
        } else {
            state.took.extend_from_slice(bytes);
            Ok(bytes.len())
        };
        self.0.1.notify_all();
        answer
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A queue of `most` bytes with `reserve` for faults, behind a pipe and in front of `file`, its two threads running.
fn running(
    most: usize,
    reserve: usize,
    file: &SlowFile,
) -> (Arc<Shared>, Marks<std::io::PipeWriter>, std::io::PipeWriter) {
    let shared = Arc::new(Shared::new(1, most, reserve));
    let (read, write) = std::io::pipe().expect("a pipe");
    let (reads, writes, file) = (Arc::clone(&shared), Arc::clone(&shared), file.clone());
    std::thread::spawn(move || reads.read(0, read));
    std::thread::spawn(move || writes.write(vec![file]));
    let marks = Marks {
        pipes: vec![write.try_clone().expect("a pipe's second writer")],
        set: 0,
    };
    (shared, marks, write)
}

/// Waits until the reading thread has queued or dropped `lines` lines.
fn until_read(shared: &Shared, lines: usize) {
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        let queue = shared.queue();
        let dropped = usize::try_from(queue.missed.lines).expect("a count of lines");
        let queued = queue
            .items
            .iter()
            .filter(|item| matches!(item, Item::Line(..)))
            .count();
        if queued + dropped >= lines {
            return;
        }
        drop(queue);
        assert!(Instant::now() < end, "the lines were never read");
        std::thread::yield_now();
    }
}

#[test]
fn a_print_never_waits_for_a_file_that_stands_and_the_order_stays() {
    let file = SlowFile::default();
    let (shared, mut marks, mut out) = running(MOST_BYTES, FAULT_RESERVE, &file);
    let (told, done) = mpsc::channel();
    // ten times what the pipe itself holds, so the reading thread must be the one that takes it
    std::thread::spawn(move || {
        for at in 0..10_000 {
            writeln!(out, "tenta request={at} {}", "x".repeat(60)).expect("the pipe takes it");
        }
        told.send(out).expect("the test waits");
    });
    let _out = done
        .recv_timeout(Duration::from_secs(20))
        .expect("the prints wait for a file that stands");
    file.until(|state| state.waits && state.took.is_empty());
    let set = marks.set();
    assert!(
        !shared.passed(set, Duration::from_millis(50)),
        "nothing is written yet"
    );
    file.change(|state| state.open = true);
    assert!(shared.passed(set, Duration::from_secs(20)));
    let took = file.until(|_| true);
    let numbers: Vec<usize> = took
        .lines()
        .map(|line| {
            let word = line.split_whitespace().nth(1).expect("a request");
            word["request=".len()..].parse().expect("its number")
        })
        .collect();
    assert_eq!(numbers, (0..10_000).collect::<Vec<_>>());
}

#[test]
fn a_full_queue_counts_what_it_drops_and_keeps_room_for_a_fault() {
    let file = SlowFile::default();
    let (shared, mut marks, mut out) = running(4_096, 1_024, &file);
    writeln!(out, "first").expect("the pipe takes it");
    file.until(|state| state.waits);
    let line = "y".repeat(99);
    for _ in 0..100 {
        writeln!(out, "{line}").expect("the pipe takes it");
    }
    until_read(&shared, 100);
    writeln!(out, "tenta request refused reason=card-lost").expect("the pipe takes it");
    let set = marks.set();
    file.change(|state| state.open = true);
    assert!(shared.passed(set, Duration::from_secs(20)));
    let took: Vec<String> = file.until(|_| true).lines().map(str::to_owned).collect();
    let kept = took.iter().filter(|kept| **kept == line).count();
    assert_eq!(kept, 3_072 / 100, "ordinary lines leave the reserve free");
    assert_eq!(took[0], "first");
    assert_eq!(
        took[kept + 1..],
        [
            format!(
                "tenta server_log dropped_lines={} dropped_bytes={} reason=the-file-took-no-more",
                100 - kept,
                (100 - kept) * 100
            ),
            "tenta request refused reason=card-lost".to_owned(),
        ],
        "the count stands where the lines would have"
    );
}

#[test]
fn the_count_is_written_when_no_line_follows() {
    let file = SlowFile::default();
    let (shared, _marks, mut out) = running(300, 0, &file);
    writeln!(out, "first").expect("the pipe takes it");
    file.until(|state| state.waits);
    writeln!(out, "{}", "z".repeat(400)).expect("the pipe takes it");
    until_read(&shared, 1);
    file.change(|state| state.open = true);
    let took = file.until(|state| state.took.ends_with(b"no-more\n"));
    assert_eq!(
        took,
        "first\ntenta server_log dropped_lines=1 dropped_bytes=401 reason=the-file-took-no-more\n"
    );
}

#[test]
fn lines_a_file_refuses_are_counted_once_it_takes_again() {
    let file = SlowFile::default();
    file.change(|state| (state.open, state.refuses) = (true, true));
    let (shared, mut marks, mut out) = running(MOST_BYTES, FAULT_RESERVE, &file);
    for line in ["one", "two"] {
        writeln!(out, "{line}").expect("the pipe takes it");
        let set = marks.set();
        assert!(
            shared.passed(set, Duration::from_secs(20)),
            "a refusing file holds no end"
        );
    }
    file.change(|state| state.refuses = false);
    writeln!(out, "three").expect("the pipe takes it");
    let set = marks.set();
    assert!(shared.passed(set, Duration::from_secs(20)));
    assert_eq!(
        file.until(|_| true),
        "tenta server_log dropped_lines=2 dropped_bytes=8 reason=the-file-took-no-more\nthree\n"
    );
}

#[test]
fn an_end_waits_no_longer_than_its_limit() {
    let file = SlowFile::default();
    let (shared, mut marks, mut out) = running(MOST_BYTES, FAULT_RESERVE, &file);
    writeln!(out, "never written").expect("the pipe takes it");
    let (set, began) = (marks.set(), Instant::now());
    assert!(!shared.passed(set, Duration::from_millis(100)));
    assert!(began.elapsed() >= Duration::from_millis(100));
    file.change(|state| state.open = true);
}

#[test]
fn a_mark_is_found_in_every_cut_and_parts_a_line_that_is_still_printed() {
    let printed = [b"one\ntw".as_slice(), MARK, b"o\nzero \0 byte\n"].concat();
    let whole = [
        Piece::Line(b"one\n".to_vec()),
        Piece::Line(b"tw".to_vec()),
        Piece::Mark,
        Piece::Line(b"o\n".to_vec()),
        Piece::Line(b"zero \0 byte\n".to_vec()),
    ];
    for at in 0..=printed.len() {
        let (mut cutter, mut pieces) = (Cutter::default(), Vec::new());
        cutter.cut(&printed[..at], |piece| pieces.push(piece));
        cutter.cut(&printed[at..], |piece| pieces.push(piece));
        assert_eq!(pieces, whole, "cut at {at}");
    }
}

#[test]
fn a_line_without_an_end_is_held_to_a_batch() {
    let mut cutter = Cutter::default();
    let mut bytes = 0;
    for _ in 0..8 {
        let mut part = vec![b'a'; BATCH_BYTES / 2];
        part[7] = 0;
        cutter.cut(&part, |piece| {
            if let Piece::Line(line) = piece {
                bytes += line.len();
            }
        });
        assert!(cutter.tail.len() <= BATCH_BYTES + BATCH_BYTES / 2);
    }
    assert_eq!(bytes + cutter.tail.len(), 4 * BATCH_BYTES);
}

#[test]
fn a_fault_is_told_from_a_counter_of_none() {
    for fault in [
        "tenta request refused reason=x",
        "thread 'main' panicked at src/x.rs:1:1:",
        "tenta: Error: no such file",
        "refused=0 fenced=1",
        "refused=03",
        "a fault",
    ] {
        assert!(reports_a_fault(fault.as_bytes()), "{fault}");
    }
    for ordinary in [
        "tenta request model=a prompt=7 tokens=9",
        "tenta prefix_cache hits=1 refused=0",
        "rounds=4 refused=0 failed_moves=0",
    ] {
        assert!(!reports_a_fault(ordinary.as_bytes()), "{ordinary}");
    }
}

/// The ends of a real process: this test program started again, on one of the ignored tests below.
#[cfg(unix)]
mod ends {
    use super::super::{END_LIMIT, begin};
    use std::io::Read;
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    fn child(name: &str) -> Child {
        Command::new(std::env::current_exe().expect("this program"))
            .args(["--ignored", "--exact", "--nocapture", "--test-threads=1"])
            .arg(format!("server_log::tests::ends::{name}"))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("this program starts")
    }

    fn text(mut from: impl Read) -> String {
        let mut text = String::new();
        from.read_to_string(&mut text).expect("the lines are text");
        text
    }

    /// Lines no pipe holds at once, so a part of them is still queued at the end.
    fn print_lines() {
        // the test program's own line is still open
        println!();
        for at in 0..5_000 {
            println!("line={at} {}", "x".repeat(60));
            eprintln!("error output line={at}");
        }
    }

    fn assert_whole(out: &str, errors: &str) {
        for (text, mark) in [(out, "line="), (errors, "error output line=")] {
            let numbers: Vec<usize> = text
                .lines()
                .filter_map(|line| line.strip_prefix(mark))
                .map(|rest| {
                    rest.split(' ')
                        .next()
                        .unwrap_or_default()
                        .parse()
                        .expect("a number")
                })
                .collect();
            assert_eq!(numbers, (0..5_000).collect::<Vec<_>>());
        }
    }

    #[test]
    #[ignore = "the child of the tests below"]
    fn prints_and_returns() {
        let printing = begin().expect("the queue begins");
        print_lines();
        print!("no line end");
        drop(printing);
        println!("\nbehind the queue");
    }

    #[test]
    #[ignore = "the child of the tests below"]
    fn prints_and_panics() {
        let _kept = std::mem::ManuallyDrop::new(begin().expect("the queue begins"));
        print_lines();
        let _ = std::thread::spawn(|| panic!("the last word")).join();
        crate::plugin::end_process_at_once(3);
    }

    #[test]
    #[ignore = "the child of the tests below"]
    fn prints_and_waits() {
        let _printing = begin().expect("the queue begins");
        print_lines();
        println!("ready");
        std::thread::sleep(Duration::from_secs(60));
    }

    #[test]
    fn a_return_writes_everything_and_gives_the_outputs_back() {
        let mut child = child("prints_and_returns");
        let errors = child.stderr.take().expect("its error output");
        let errors = std::thread::spawn(move || text(errors));
        let out = text(child.stdout.take().expect("its output"));
        assert!(child.wait().expect("the child ends").success());
        assert_whole(&out, &errors.join().expect("the error output"));
        assert!(out.contains("no line end\nbehind the queue\n"), "{out}");
    }

    #[test]
    fn a_panic_is_written_before_an_end_at_once() {
        let mut child = child("prints_and_panics");
        let errors = child.stderr.take().expect("its error output");
        let errors = std::thread::spawn(move || text(errors));
        let out = text(child.stdout.take().expect("its output"));
        assert_eq!(child.wait().expect("the child ends").code(), Some(3));
        let errors = errors.join().expect("the error output");
        assert_whole(&out, &errors);
        assert!(errors.contains("the last word"), "{errors}");
    }

    fn signal(child: &Child, name: &str) {
        let sent = Command::new("kill")
            .args([name, &child.id().to_string()])
            .status()
            .expect("kill runs");
        assert!(sent.success());
    }

    #[test]
    fn a_stop_signal_writes_everything_and_ends_as_the_signal_does() {
        for (name, number) in [("-TERM", 15), ("-INT", 2)] {
            let mut child = child("prints_and_waits");
            let errors = child.stderr.take().expect("its error output");
            let errors = std::thread::spawn(move || text(errors));
            let mut from = child.stdout.take().expect("its output");
            let (mut out, mut bytes) = (Vec::new(), [0; 4_096]);
            while !out.ends_with(b"ready\n") {
                let read = from.read(&mut bytes).expect("its output");
                assert!(read > 0, "the child ended by itself");
                out.extend_from_slice(&bytes[..read]);
            }
            signal(&child, name);
            let ended = child.wait().expect("the child ends");
            assert_eq!(ended.signal(), Some(number), "{ended}");
            assert_whole(
                std::str::from_utf8(&out).expect("the lines are text"),
                &errors.join().expect("the error output"),
            );
        }
    }

    /// Nobody reads on in the child's output here: its file stands for ever.
    #[test]
    fn a_dead_disk_holds_an_end_no_longer_than_the_limit_and_a_second_signal_ends_it_at_once() {
        for second in [false, true] {
            let mut child = child("prints_and_waits");
            let mut from = child.stdout.take().expect("its output");
            let (mut seen, mut byte) = (Vec::new(), [0]);
            // the first line is out, so the queue has begun; its writer stands behind what a pipe holds
            while !seen.ends_with(b"line=0 ") {
                from.read_exact(&mut byte).expect("its output");
                seen.push(byte[0]);
            }
            std::thread::sleep(Duration::from_millis(300));
            let began = Instant::now();
            signal(&child, "-TERM");
            if second {
                std::thread::sleep(Duration::from_millis(200));
                signal(&child, "-TERM");
            }
            let ended = child.wait().expect("the child ends");
            assert_eq!(ended.signal(), Some(15), "{ended}");
            let took = began.elapsed();
            if second {
                assert!(took < END_LIMIT, "{took:?}");
            } else {
                assert!(took >= END_LIMIT && took < END_LIMIT * 5, "{took:?}");
            }
        }
    }
}
