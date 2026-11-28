// =============================================================================
// File: model.rs
// Description: Compile, load and predict with a Core ML model from safe Rust; every failure a typed refusal.
// Example: let model = CoreMlModel::load(&CoreMlCompiledModel::compile(path)?, CoreMlComputeUnits::CpuAndNeuralEngine)?
// =============================================================================
//! The smallest path from Rust to a Core ML prediction: compile a `.mlmodel`/`.mlpackage` at run
//! time, load it under a chosen `MLComputeUnits`, bind one multi-array input, read one multi-array
//! output. Which processor ran each operation is Core ML's decision; this layer does not know it
//! and does not claim it (`ARCHITECTURE.md` §11.3, `evidence/TF-P02-075/summary.md`).

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use crate::error::CoreMlError;
use crate::ffi;
use crate::layout::{encode_elements, gather, scatter};
use crate::program::{CoreMlArrayType, CoreMlComputeUnits};

fn path_text(path: &Path) -> Result<&str, CoreMlError> {
    path.to_str()
        .filter(|text| !text.contains('\0'))
        .ok_or_else(|| CoreMlError::InvalidPath(path.display().to_string()))
}

/// A compiled `.mlmodelc` directory produced by `+[MLModel compileModelAtURL:error:]`.
///
/// Core ML writes the compiled model to `$TMPDIR/<source file stem>.mlmodelc`, a name taken from the
/// source file alone, so two sources of the same name would compile to one path. Compilation is
/// therefore serialised in this process, and the result moved at once into a fresh directory this
/// type creates and owns; dropping it removes that directory and nothing else. Another process
/// compiling a same-named source at the same instant can still collide in Core ML's path.
#[derive(Debug)]
pub struct CoreMlCompiledModel {
    home: PathBuf,
    directory: PathBuf,
}

/// Serialises compile-and-move within the process and numbers the owned directories.
static COMPILATIONS: Mutex<u64> = Mutex::new(0);

impl CoreMlCompiledModel {
    /// Compiles the model at `model`.
    ///
    /// # Errors
    ///
    /// [`CoreMlError::UnsupportedSystem`] below macOS 13 / iOS 16 or without a needed class,
    /// [`CoreMlError::InvalidPath`], and [`CoreMlError::Compile`] with Core ML's text or the
    /// reason the compiled model could not be moved into its own directory.
    pub fn compile(model: &Path) -> Result<Self, CoreMlError> {
        ffi::system_supported().map_err(CoreMlError::UnsupportedSystem)?;
        let source = path_text(model)?;
        let mut count = COMPILATIONS.lock().unwrap_or_else(PoisonError::into_inner);
        let produced = PathBuf::from(ffi::compile_model(source).map_err(CoreMlError::Compile)?);
        // On any failure below, Core ML's fresh output is removed rather than left behind.
        let abandon = |reason: String| {
            let _ = std::fs::remove_dir_all(&produced);
            CoreMlError::Compile(reason)
        };
        let Some(name) = produced.file_name().map(ToOwned::to_owned) else {
            return Err(abandon(format!(
                "the compiled path {} has no name",
                produced.display()
            )));
        };
        // A directory of this name may survive a crashed process whose id was reused; the
        // counter then moves on to a free name.
        let home = loop {
            *count += 1;
            let candidate = std::env::temp_dir().join(format!(
                "tenta-core-ml-{}-{}",
                std::process::id(),
                *count
            ));
            match std::fs::create_dir(&candidate) {
                Ok(()) => break candidate,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => {
                    return Err(abandon(format!(
                        "{} was not created: {error}",
                        candidate.display()
                    )));
                }
            }
        };
        let directory = home.join(name);
        if let Err(error) = std::fs::rename(&produced, &directory) {
            let _ = std::fs::remove_dir(&home);
            return Err(abandon(format!(
                "{} was not moved to {}: {error}",
                produced.display(),
                directory.display()
            )));
        }
        Ok(Self { home, directory })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.directory
    }
}

impl Drop for CoreMlCompiledModel {
    fn drop(&mut self) {
        // The directory is this owner's alone. One that cannot be removed stays in the temporary
        // directory, which the system cleans; a destructor has nothing else to do with the failure.
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

/// One loaded model. It borrows the compiled directory, so the directory outlives it.
pub struct CoreMlModel<'compiled> {
    model: ffi::MlModel,
    units: CoreMlComputeUnits,
    compiled: PhantomData<&'compiled CoreMlCompiledModel>,
}

/// A multi-array output, widened to `f32` in row-major logical order.
#[derive(Clone, Debug, PartialEq)]
pub struct CoreMlOutput {
    shape: Vec<usize>,
    strides: Vec<usize>,
    element: CoreMlArrayType,
    values: Vec<f32>,
}

impl CoreMlOutput {
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The strides, in elements, of the multi-array Core ML answered; wider than the shape when
    /// Core ML padded its rows.
    #[must_use]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// The element type Core ML answered, before widening.
    #[must_use]
    pub fn element(&self) -> CoreMlArrayType {
        self.element
    }

    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

impl<'compiled> CoreMlModel<'compiled> {
    /// Loads `compiled` with `units`.
    ///
    /// # Errors
    ///
    /// [`CoreMlError::UnsupportedSystem`], [`CoreMlError::InvalidPath`], and
    /// [`CoreMlError::Load`] with Core ML's text.
    pub fn load(
        compiled: &'compiled CoreMlCompiledModel,
        units: CoreMlComputeUnits,
    ) -> Result<Self, CoreMlError> {
        ffi::system_supported().map_err(CoreMlError::UnsupportedSystem)?;
        let model = ffi::MlModel::load(path_text(compiled.path())?, units.raw())
            .map_err(CoreMlError::Load)?;
        Ok(Self {
            model,
            units,
            compiled: PhantomData,
        })
    }

    /// The compute units this model was loaded with: a preference Core ML was given, not where
    /// it ran.
    #[must_use]
    pub fn units(&self) -> CoreMlComputeUnits {
        self.units
    }

    /// Runs one prediction: `values` (row-major, `shape`) become a multi-array of `element` bound
    /// to `input`, and the multi-array Core ML answers under `output` is read back.
    ///
    /// # Errors
    ///
    /// [`CoreMlError::ShapeMismatch`] when `values` does not fill `shape` or Core ML made an array
    /// of another shape; [`CoreMlError::ArrayLayout`] for an empty shape or a dimension of zero,
    /// before Core ML sees it; [`CoreMlError::ValueOutOfRange`] for a value `element` cannot hold;
    /// a shape the model does not take is Core ML's [`CoreMlError::Prediction`];
    /// [`CoreMlError::Array`], [`CoreMlError::Prediction`] with Core ML's text;
    /// [`CoreMlError::MissingOutput`], [`CoreMlError::UnsupportedOutputType`],
    /// [`CoreMlError::ArrayLayout`] and [`CoreMlError::HandlerNotCalled`].
    pub fn predict(
        &self,
        input: &str,
        element: CoreMlArrayType,
        shape: &[usize],
        values: &[f32],
        output: &str,
    ) -> Result<CoreMlOutput, CoreMlError> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(CoreMlError::ArrayLayout {
                reason: format!("shape {shape:?} has no elements"),
            });
        }
        let count = shape
            .iter()
            .try_fold(1usize, |product, &size| product.checked_mul(size));
        if count != Some(values.len()) {
            return Err(CoreMlError::ShapeMismatch {
                expected: shape.to_vec(),
                actual: vec![values.len()],
            });
        }
        let encoded = encode_elements(values, element)?;
        let mut array = ffi::MultiArray::new(shape, element.raw()).map_err(CoreMlError::Array)?;
        let made = dimensions(&array.shape())?;
        if made != shape {
            return Err(CoreMlError::ShapeMismatch {
                expected: shape.to_vec(),
                actual: made,
            });
        }
        // The strides that describe the bytes are the ones Core ML passes with them.
        let mut outcome = Ok(());
        let called = array.write_bytes(|bytes, strides| {
            outcome = scatter(&encoded, shape, strides, element, bytes);
        });
        if !called {
            return Err(CoreMlError::HandlerNotCalled);
        }
        outcome?;

        let answered = self
            .model
            .predict(input, &array, output)
            .map_err(CoreMlError::Prediction)?
            .ok_or_else(|| CoreMlError::MissingOutput(output.to_owned()))?;
        let raw_type = answered.data_type();
        let answered_element = CoreMlArrayType::from_raw(raw_type)
            .ok_or(CoreMlError::UnsupportedOutputType(raw_type))?;
        let answered_shape = dimensions(&answered.shape())?;
        let answered_strides = answered.strides();
        let mut read = Err(CoreMlError::HandlerNotCalled);
        let called = answered.read_bytes(|bytes| {
            read = gather(bytes, &answered_shape, &answered_strides, answered_element);
        });
        if !called {
            return Err(CoreMlError::HandlerNotCalled);
        }
        let values = read?;
        Ok(CoreMlOutput {
            shape: answered_shape,
            strides: dimensions(&answered_strides)?,
            element: answered_element,
            values,
        })
    }
}

/// A multi-array shape or stride list as `usize`, refusing a negative entry.
fn dimensions(values: &[isize]) -> Result<Vec<usize>, CoreMlError> {
    values
        .iter()
        .map(|&value| {
            usize::try_from(value).map_err(|_| CoreMlError::ArrayLayout {
                reason: format!("negative entry {value} in {values:?}"),
            })
        })
        .collect()
}
