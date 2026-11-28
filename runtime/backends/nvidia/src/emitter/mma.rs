// =============================================================================
// File: mma.rs
// Description: Typed tensor-core instructions of the builder. Each refuses, at build time, a target
//              that does not have the form (ADR-0059, decision 5). Fragment layouts are the measured
//              ones of `evidence/TF-P02-105/spark-baselines.md`.
// Example: k.mma_block_scaled_fp4_m16n8k64(c, a, b, sa, sb, selector)?
// =============================================================================

use super::builder::{EmitError, KernelBuilder, Reg, RegClass};

fn expect(regs: &[Reg], class: RegClass, what: &'static str) -> Result<(), EmitError> {
    if regs.iter().all(|r| r.class() == class) {
        Ok(())
    } else {
        Err(EmitError::BadOperand(what))
    }
}

impl KernelBuilder {
    /// `mma.sync.aligned.m16n8k64 ... kind::mxf4nvf4.block_scale.scale_vec::2X ... e2m1.e2m1 ... ue8m0`:
    /// 16x8 f32 accumulators in `c` (`d == c`), A in four and B in two `B32` registers of eight E2M1
    /// codes each, and the E8M0 scales of the two 32-element k-blocks in bytes 0 and 1 of `scale_a` and
    /// `scale_b`. `selector` is a `B16` register holding zero (byte-id and thread-id 0: lane `4g` supplies
    /// row and column `g`, lane `4g+1` row `g+8` of A).
    ///
    /// # Errors
    /// [`EmitError::UnsupportedOnTarget`] on a target without block-scaled FP4, or
    /// [`EmitError::BadOperand`] for a register of the wrong class.
    pub fn mma_mxfp4_m16n8k64(
        &mut self,
        c: [Reg; 4],
        a: [Reg; 4],
        b: [Reg; 2],
        scale_a: Reg,
        scale_b: Reg,
        selector: Reg,
    ) -> Result<&mut Self, EmitError> {
        self.mma_mxfp4_m16n8k64_selected(c, a, b, scale_a, scale_b, [selector, selector])
    }

    /// As [`Self::mma_mxfp4_m16n8k64`] with the scale operands' byte-id and thread-id separate (`selectors` is
    /// `[byte_id, thread_id]`): `byte_id` 0 or 2
    /// takes the two scales from bytes 0 and 1 or 2 and 3 of `scale_a` and `scale_b`, `thread_id` the lane of a
    /// quad that supplies them (0: lane `4g` row `g`, lane `4g+1` row `g+8` of A).
    ///
    /// # Errors
    /// As [`Self::mma_mxfp4_m16n8k64`].
    pub fn mma_mxfp4_m16n8k64_selected(
        &mut self,
        c: [Reg; 4],
        a: [Reg; 4],
        b: [Reg; 2],
        scale_a: Reg,
        scale_b: Reg,
        selectors: [Reg; 2],
    ) -> Result<&mut Self, EmitError> {
        if !self.target().supports_block_scaled_fp4_mma() {
            return Err(EmitError::UnsupportedOnTarget {
                target: self.target(),
                what: "mma kind::mxf4nvf4.block_scale (MXFP4)",
            });
        }
        expect(&c, RegClass::F32, "accumulators must be F32")?;
        expect(&a, RegClass::B32, "A fragment must be B32")?;
        expect(&b, RegClass::B32, "B fragment must be B32")?;
        expect(&[scale_a, scale_b], RegClass::B32, "scales must be B32")?;
        expect(&selectors, RegClass::B16, "selectors must be B16")?;
        let acc = format!("{{{},{},{},{}}}", c[0], c[1], c[2], c[3]);
        self.line(format!(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 \
             {acc}, {{{},{},{},{}}}, {{{},{}}}, {acc}, {scale_a}, {{{}, {}}}, {scale_b}, {{{}, {}}};",
            a[0], a[1], a[2], a[3], b[0], b[1], selectors[0], selectors[1], selectors[0], selectors[1]
        ));
        Ok(self)
    }

    /// `mma.sync.aligned.m16n8k64 ... kind::mxf4nvf4.block_scale.scale_vec::4X ... e2m1.e2m1 ... ue4m3`: as
    /// [`Self::mma_mxfp4_m16n8k64`] with **NVFP4** scales, one unsigned E4M3 byte for each of the four sixteen-element
    /// blocks of the 64-element step, bytes 0 to 3 of `scale_a` and `scale_b` in k order.
    ///
    /// # Errors
    /// As [`Self::mma_mxfp4_m16n8k64`].
    pub fn mma_nvfp4_m16n8k64(
        &mut self,
        c: [Reg; 4],
        a: [Reg; 4],
        b: [Reg; 2],
        scale_a: Reg,
        scale_b: Reg,
        selector: Reg,
    ) -> Result<&mut Self, EmitError> {
        if !self.target().supports_block_scaled_fp4_mma() {
            return Err(EmitError::UnsupportedOnTarget {
                target: self.target(),
                what: "mma kind::mxf4nvf4.block_scale (NVFP4)",
            });
        }
        expect(&c, RegClass::F32, "accumulators must be F32")?;
        expect(&a, RegClass::B32, "A fragment must be B32")?;
        expect(&b, RegClass::B32, "B fragment must be B32")?;
        expect(&[scale_a, scale_b], RegClass::B32, "scales must be B32")?;
        expect(&[selector], RegClass::B16, "selector must be B16")?;
        let acc = format!("{{{},{},{},{}}}", c[0], c[1], c[2], c[3]);
        self.line(format!(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 \
             {acc}, {{{},{},{},{}}}, {{{},{}}}, {acc}, {scale_a}, {{{selector}, {selector}}}, {scale_b}, {{{selector}, {selector}}};",
            a[0], a[1], a[2], a[3], b[0], b[1]
        ));
        Ok(self)
    }

    /// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, `d = a * b + c`: 16x8 `f32` results in `d` and addend in `c`
    /// (`F32` registers), A in four and B in two `B32` registers of two `f16` each (the lower half the lower `k`).
    ///
    /// # Errors
    /// [`EmitError::BadOperand`] for a register of the wrong class.
    pub fn mma_f16_m16n8k16_to(
        &mut self,
        d: [Reg; 4],
        a: [Reg; 4],
        b: [Reg; 2],
        c: [Reg; 4],
    ) -> Result<&mut Self, EmitError> {
        expect(&d, RegClass::F32, "results must be F32")?;
        expect(&c, RegClass::F32, "accumulators must be F32")?;
        expect(&a, RegClass::B32, "A fragment must be B32")?;
        expect(&b, RegClass::B32, "B fragment must be B32")?;
        let quad = |r: [Reg; 4]| format!("{{{},{},{},{}}}", r[0], r[1], r[2], r[3]);
        self.line(format!(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {}, {{{},{},{},{}}}, {{{},{}}}, {};",
            quad(d),
            a[0],
            a[1],
            a[2],
            a[3],
            b[0],
            b[1],
            quad(c)
        ));
        Ok(self)
    }

    /// `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`, `d = a * b + c`: 16x8 `f32` results in `d` and addend in
    /// `c` (`F32` registers), A in four and B in two `B32` registers of one TF32 value each (`cvt.rna.tf32.f32`'s
    /// result): `a0` row `g` column `tq`, `a1` row `g + 8`, `a2` and `a3` column `tq + 4`; `b0` row `tq` column `g`,
    /// `b1` row `tq + 4`.
    ///
    /// # Errors
    /// [`EmitError::BadOperand`] for a register of the wrong class.
    pub fn mma_tf32_m16n8k8_to(
        &mut self,
        d: [Reg; 4],
        a: [Reg; 4],
        b: [Reg; 2],
        c: [Reg; 4],
    ) -> Result<&mut Self, EmitError> {
        expect(&d, RegClass::F32, "results must be F32")?;
        expect(&c, RegClass::F32, "accumulators must be F32")?;
        expect(&a, RegClass::B32, "A fragment must be B32")?;
        expect(&b, RegClass::B32, "B fragment must be B32")?;
        let quad = |r: [Reg; 4]| format!("{{{},{},{},{}}}", r[0], r[1], r[2], r[3]);
        self.line(format!(
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {}, {}, {{{},{}}}, {};",
            quad(d),
            quad(a),
            b[0],
            b[1],
            quad(c)
        ));
        Ok(self)
    }

    /// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`: 16x8 f32 accumulators in `c` (`d == c`), A in
    /// four and B in two `B32` registers of two BF16 values each (the lower half the lower `k`).
    ///
    /// # Errors
    /// [`EmitError::BadOperand`] for a register of the wrong class.
    pub fn mma_bf16_m16n8k16(
        &mut self,
        c: [Reg; 4],
        a: [Reg; 4],
        b: [Reg; 2],
    ) -> Result<&mut Self, EmitError> {
        expect(&c, RegClass::F32, "accumulators must be F32")?;
        expect(&a, RegClass::B32, "A fragment must be B32")?;
        expect(&b, RegClass::B32, "B fragment must be B32")?;
        let acc = format!("{{{},{},{},{}}}", c[0], c[1], c[2], c[3]);
        self.line(format!(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {acc}, {{{},{},{},{}}}, {{{},{}}}, {acc};",
            a[0], a[1], a[2], a[3], b[0], b[1]
        ));
        Ok(self)
    }

    /// `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`: 16x8 `f32` accumulators in four `F32` registers `c`
    /// (`d == c`), A in four and B in two `B32` registers of four E4M3 codes each, laid out as the fragments of
    /// [`Self::mma_s8_m16n8k32`] (needs `sm_89` or later).
    ///
    /// # Errors
    /// [`EmitError::BadOperand`] for a register of the wrong class.
    pub fn mma_e4m3_m16n8k32(
        &mut self,
        c: [Reg; 4],
        a: [Reg; 4],
        b: [Reg; 2],
    ) -> Result<&mut Self, EmitError> {
        expect(&c, RegClass::F32, "accumulators must be F32")?;
        expect(&a, RegClass::B32, "A fragment must be B32")?;
        expect(&b, RegClass::B32, "B fragment must be B32")?;
        let acc = format!("{{{},{},{},{}}}", c[0], c[1], c[2], c[3]);
        self.line(format!(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {acc}, {{{},{},{},{}}}, {{{},{}}}, {acc};",
            a[0], a[1], a[2], a[3], b[0], b[1]
        ));
        Ok(self)
    }

    /// `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`: 16x8 `s32` accumulators in four `B32` registers `c`
    /// (`d == c`), A in four and B in two `B32` registers of four `s8` each (the lower byte the lower `k`;
    /// A: `a0` row g, `k = 4t..4t+3`, `a1` row g+8 the same, `a2`, `a3` the same for `k + 16`; B: `b0` column g,
    /// `k = 4t..4t+3`, `b1` the same for `k + 16`).
    ///
    /// # Errors
    /// [`EmitError::BadOperand`] for a register of the wrong class.
    pub fn mma_s8_m16n8k32(
        &mut self,
        c: [Reg; 4],
        a: [Reg; 4],
        b: [Reg; 2],
    ) -> Result<&mut Self, EmitError> {
        self.mma_s8_m16n8k32_to(c, a, b, c)
    }

    /// As [`Self::mma_s8_m16n8k32`] with the result `d` apart from the addend `c`: `d = a * b + c`, `c` unchanged.
    ///
    /// # Errors
    /// [`EmitError::BadOperand`] for a register of the wrong class.
    pub fn mma_s8_m16n8k32_to(
        &mut self,
        d: [Reg; 4],
        a: [Reg; 4],
        b: [Reg; 2],
        c: [Reg; 4],
    ) -> Result<&mut Self, EmitError> {
        expect(&d, RegClass::B32, "results must be B32")?;
        expect(&c, RegClass::B32, "accumulators must be B32")?;
        expect(&a, RegClass::B32, "A fragment must be B32")?;
        expect(&b, RegClass::B32, "B fragment must be B32")?;
        let quad = |r: [Reg; 4]| format!("{{{},{},{},{}}}", r[0], r[1], r[2], r[3]);
        self.line(format!(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {}, {{{},{},{},{}}}, {{{},{}}}, {};",
            quad(d),
            a[0],
            a[1],
            a[2],
            a[3],
            b[0],
            b[1],
            quad(c)
        ));
        Ok(self)
    }

    /// `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`, `d = a * b + c`: as [`Self::mma_s8_m16n8k32_to`] with the
    /// four bytes of each A register unsigned (0..255) and B signed.
    ///
    /// # Errors
    /// [`EmitError::BadOperand`] for a register of the wrong class.
    pub fn mma_u8s8_m16n8k32_to(
        &mut self,
        d: [Reg; 4],
        a: [Reg; 4],
        b: [Reg; 2],
        c: [Reg; 4],
    ) -> Result<&mut Self, EmitError> {
        expect(&d, RegClass::B32, "results must be B32")?;
        expect(&c, RegClass::B32, "accumulators must be B32")?;
        expect(&a, RegClass::B32, "A fragment must be B32")?;
        expect(&b, RegClass::B32, "B fragment must be B32")?;
        let quad = |r: [Reg; 4]| format!("{{{},{},{},{}}}", r[0], r[1], r[2], r[3]);
        self.line(format!(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {}, {{{},{},{},{}}}, {{{},{}}}, {};",
            quad(d),
            a[0],
            a[1],
            a[2],
            a[3],
            b[0],
            b[1],
            quad(c)
        ));
        Ok(self)
    }

    /// `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32`, `d = a * b + c`: 16x8 `s32` results in `d`, A in two
    /// `B32` registers of four `s8` (`a0` row g, `k = 4t..4t+3`; `a1` row g+8, the same `k`), B in one (column g,
    /// `k = 4t..4t+3`); `c` unchanged.
    ///
    /// # Errors
    /// [`EmitError::BadOperand`] for a register of the wrong class.
    pub fn mma_s8_m16n8k16_to(
        &mut self,
        d: [Reg; 4],
        a: [Reg; 2],
        b: Reg,
        c: [Reg; 4],
    ) -> Result<&mut Self, EmitError> {
        expect(&d, RegClass::B32, "results must be B32")?;
        expect(&c, RegClass::B32, "accumulators must be B32")?;
        expect(&a, RegClass::B32, "A fragment must be B32")?;
        expect(&[b], RegClass::B32, "B fragment must be B32")?;
        let quad = |r: [Reg; 4]| format!("{{{},{},{},{}}}", r[0], r[1], r[2], r[3]);
        self.line(format!(
            "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {}, {{{},{}}}, {{{}}}, {};",
            quad(d),
            a[0],
            a[1],
            b,
            quad(c)
        ));
        Ok(self)
    }
}
