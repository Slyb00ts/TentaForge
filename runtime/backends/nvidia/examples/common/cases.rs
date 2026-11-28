// =============================================================================
// File: cases.rs
// Description: Shared by the kernel-vector examples: writes `kernel.ptx`, input and expected files and the
//              `cases.txt` that `evidence/TF-P02-105/scripts/mma/run_cases.c` runs on the device.
// Example: #[path = "common/cases.rs"] mod cases;
// =============================================================================

#![allow(dead_code)]

use std::{fmt::Write as _, fs, path::PathBuf};

pub struct Cases {
    dir: PathBuf,
    text: String,
    files: usize,
}

pub fn words(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn u16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Cases {
    pub fn new(dir: &str, entry: &str, ptx: &str) -> Self {
        let dir = PathBuf::from(dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("kernel.ptx"), ptx).unwrap();
        Self {
            dir,
            text: format!("kernel {entry}\n"),
            files: 0,
        }
    }

    fn file(&mut self, bytes: &[u8]) -> String {
        let name = format!("f{}.bin", self.files);
        self.files += 1;
        fs::write(self.dir.join(&name), bytes).unwrap();
        name
    }

    /// Starts a case: `grid`, `block`, dynamic shared bytes.
    pub fn begin(&mut self, label: &str, grid: [u32; 3], block: [u32; 3], shared: u32) {
        let _ = writeln!(
            self.text,
            "case {label} {} {} {} {} {} {} {shared}",
            grid[0], grid[1], grid[2], block[0], block[1], block[2]
        );
    }

    pub fn input(&mut self, bytes: &[u8]) {
        let f = self.file(bytes);
        let _ = writeln!(self.text, "in {f}");
    }

    pub fn output(&mut self, expected: &[u8]) {
        let f = self.file(expected);
        let _ = writeln!(self.text, "out {f}");
    }

    pub fn in_out(&mut self, init: &[u8], expected: &[u8]) {
        let (a, b) = (self.file(init), self.file(expected));
        let _ = writeln!(self.text, "io {a} {b}");
    }

    pub fn u32(&mut self, v: u32) {
        let _ = writeln!(self.text, "u32 {v}");
    }

    pub fn f32(&mut self, v: f32) {
        let _ = writeln!(self.text, "f32 {}", v.to_bits());
    }

    pub fn end(&mut self) {
        self.text.push_str("end\n");
    }

    pub fn finish(self) {
        fs::write(self.dir.join("cases.txt"), self.text).unwrap();
    }
}
