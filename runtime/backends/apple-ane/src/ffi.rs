// =============================================================================
// File: ffi.rs
// Description: The crate's only unsafe boundary: typed Objective-C messages to Core ML and Foundation.
// Example: let compiled = ffi::compile_model("/tmp/linear.mlmodel")?
// =============================================================================
//! Every Objective-C message this crate sends is written once, here, as a safe function with the
//! exact C signature of the method it names. Nothing outside this module sees a raw pointer. The
//! pattern is `tenta-backend-apple-gpu`'s `ffi.rs`; the two crates share no code because neither
//! depends on the other and the surface is small.
//!
//! **Ownership.** [`Object`] holds exactly one retain. `alloc`/`init…` and `new` answer an object
//! the caller owns (+1), taken with [`Object::owned`]; every other returned object is autoreleased
//! and retained with [`Object::retained`]. Every function that receives an autoreleased object or
//! an `NSError` runs inside its own [`Pool`].
//!
//! **Blocks.** `-[MLMultiArray getBytesWithHandler:]` and `getMutableBytesWithHandler:` (macOS
//! 12.3, iOS 15.4) take an Objective-C block; their documented replacement, the `dataPointer`
//! property, is deprecated. A block is built here by hand following the public Clang "Block
//! Implementation Specification": a stack block (`_NSConcreteStackBlock`) without captured objects
//! or copy helpers, whose one captured word points at a Rust closure on this frame. Both handlers
//! are declared `NS_NOESCAPE` in `MLMultiArray.h`, so Core ML calls them before the message
//! returns and keeps no reference; [`MultiArray::read_bytes`] and [`MultiArray::write_bytes`]
//! report whether the handler was called, and the safe layer refuses if not. The closures are
//! `Send`, so a handler run on another thread while this one waits is still sound. A panic inside a
//! handler cannot unwind through the `extern "C"` frame and aborts the process.
//!
//! **Exceptions.** A message an object does not answer raises an Objective-C exception, which
//! cannot unwind through these frames and aborts. Messages newer than macOS 13 / iOS 16 are not
//! sent before [`system_supported`] has checked the system version and the classes.
#![allow(unsafe_code)]

use std::ffi::{CStr, c_char, c_int, c_ulong, c_void};
use std::ptr::{self, NonNull};

type RawId = *mut c_void;
type RawSel = *const c_void;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> RawId;
    fn sel_registerName(name: *const c_char) -> RawSel;
    fn objc_msgSend();
    fn objc_retain(object: RawId) -> RawId;
    fn objc_release(object: RawId);
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

// libSystem (libclosure), linked into every Apple process: the class of a stack block.
unsafe extern "C" {
    static _NSConcreteStackBlock: [*const c_void; 32];
}

// Foundation supplies `NSString`, `NSURL`, `NSNumber`, `NSArray`, `NSDictionary`, `NSProcessInfo`.
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}

// Core ML supplies `MLModel` and its companions; linking it makes `objc_getClass` resolve them.
#[link(name = "CoreML", kind = "framework")]
unsafe extern "C" {}

/// `NSUTF8StringEncoding`.
const UTF8_ENCODING: usize = 4;
/// `BLOCK_HAS_SIGNATURE`: the descriptor carries an Objective-C type encoding.
const BLOCK_HAS_SIGNATURE: c_int = 1 << 30;

/// One message's argument list, sent through `objc_msgSend` cast to its exact C signature.
///
/// # Safety
///
/// The implementor of a call site guarantees that `receiver` responds to `selector` with exactly
/// the argument types of `Self` and the return type `R`. Arm64 has no `_stret` variants, so one
/// entry point serves every signature.
trait Arguments {
    unsafe fn send<R>(self, receiver: RawId, selector: RawSel) -> R;
}

macro_rules! arguments {
    ($($kind:ident $value:ident),*) => {
        impl<$($kind: Copy),*> Arguments for ($($kind,)*) {
            unsafe fn send<R>(self, receiver: RawId, selector: RawSel) -> R {
                let ($($value,)*) = self;
                // SAFETY: a function pointer to `objc_msgSend` reinterpreted as the C signature of
                // the method; the caller of `send` vouches for that signature.
                let function: unsafe extern "C" fn(RawId, RawSel $(, $kind)*) -> R = unsafe {
                    std::mem::transmute::<unsafe extern "C" fn(), _>(objc_msgSend)
                };
                // SAFETY: as above.
                unsafe { function(receiver, selector $(, $value)*) }
            }
        }
    };
}

arguments!();
arguments!(A a);
arguments!(A a, B b);
arguments!(A a, B b, C c);

fn selector(name: &CStr) -> RawSel {
    // SAFETY: `name` is NUL-terminated; registering a selector has no other precondition.
    unsafe { sel_registerName(name.as_ptr()) }
}

/// Sends `name` to `receiver`.
///
/// # Safety
///
/// `receiver` is a live object that answers `name` with exactly `A` and `R`.
unsafe fn send<A: Arguments, R>(receiver: RawId, name: &CStr, arguments: A) -> R {
    // SAFETY: forwarded from the caller.
    unsafe { arguments.send(receiver, selector(name)) }
}

/// An autorelease pool for the duration of one operation.
struct Pool(*mut c_void);

impl Pool {
    fn push() -> Self {
        // SAFETY: pushing a pool has no precondition; `Drop` pops the same token on this thread.
        Self(unsafe { objc_autoreleasePoolPush() })
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: the token came from `objc_autoreleasePoolPush` on this thread (`Pool` is neither
        // `Send` nor `Sync`), and pools are popped in reverse order because each is a scope.
        unsafe { objc_autoreleasePoolPop(self.0) }
    }
}

/// An Objective-C object holding exactly one retain. Neither `Send` nor `Sync`: this crate makes
/// no claim about the thread safety of the Core ML objects it holds.
struct Object(NonNull<c_void>);

impl Object {
    /// Takes ownership of a +1 reference.
    ///
    /// # Safety
    ///
    /// `raw` is null or an object the caller owns one retain of.
    unsafe fn owned(raw: RawId) -> Option<Self> {
        NonNull::new(raw).map(Self)
    }

    /// Retains an autoreleased or borrowed reference.
    ///
    /// # Safety
    ///
    /// `raw` is null or a live object.
    unsafe fn retained(raw: RawId) -> Option<Self> {
        // SAFETY: forwarded from the caller; `objc_retain` returns its argument.
        NonNull::new(raw)
            .map(|object| Self(unsafe { NonNull::new_unchecked(objc_retain(object.as_ptr())) }))
    }

    fn raw(&self) -> RawId {
        self.0.as_ptr()
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: `self` owns one retain, released exactly once.
        unsafe { objc_release(self.raw()) }
    }
}

fn class(name: &CStr) -> Option<RawId> {
    // SAFETY: `name` is NUL-terminated; a missing class answers null.
    let class = unsafe { objc_getClass(name.as_ptr()) };
    (!class.is_null()).then_some(class)
}

fn class_named(name: &CStr) -> Result<RawId, String> {
    class(name).ok_or_else(|| format!("the class {}", name.to_string_lossy()))
}

/// A new `NSString` copied from `text`, owned.
fn string(text: &str) -> Result<Object, String> {
    let class = class_named(c"NSString")?;
    // SAFETY: `+alloc` answers an uninitialised instance the caller owns; `-initWithBytes:length:
    // encoding:` consumes it and answers an owned string or nil. `text` outlives the call.
    unsafe {
        let allocated: RawId = send(class, c"alloc", ());
        let initialised: RawId = send(
            allocated,
            c"initWithBytes:length:encoding:",
            (text.as_ptr().cast::<c_void>(), text.len(), UTF8_ENCODING),
        );
        Object::owned(initialised)
    }
    .ok_or_else(|| "a string could not be created".to_owned())
}

/// The UTF-8 contents of an `NSString`. Called inside a [`Pool`].
fn read_string(object: RawId) -> String {
    if object.is_null() {
        return String::new();
    }
    // SAFETY: `object` is a live `NSString`; `-UTF8String` answers a NUL-terminated buffer valid
    // until the enclosing pool drains, copied before this function returns.
    unsafe {
        let text: *const c_char = send(object, c"UTF8String", ());
        if text.is_null() {
            String::new()
        } else {
            CStr::from_ptr(text).to_string_lossy().into_owned()
        }
    }
}

/// The description of an `NSError`, or `fallback`. Called inside a [`Pool`].
fn describe_error(error: RawId, fallback: &str) -> String {
    if error.is_null() {
        return fallback.to_owned();
    }
    // SAFETY: `error` is a live `NSError`; `-localizedDescription` answers an autoreleased string.
    let description: RawId = unsafe { send(error, c"localizedDescription", ()) };
    read_string(description)
}

/// An `NSURL` for a file path. Called inside a [`Pool`]; the answer is autoreleased.
fn file_url(path: &str) -> Result<RawId, String> {
    let class = class_named(c"NSURL")?;
    let text = string(path)?;
    // SAFETY: `+[NSURL fileURLWithPath:]` takes an `NSString` and answers an autoreleased URL.
    let url: RawId = unsafe { send(class, c"fileURLWithPath:", (text.raw(),)) };
    if url.is_null() {
        Err(format!("no file URL for `{path}`"))
    } else {
        Ok(url)
    }
}

/// `NSOperatingSystemVersion`, three `NSInteger`s returned by value (through `x8` on arm64).
#[repr(C)]
#[derive(Clone, Copy)]
struct OperatingSystemVersion {
    major: isize,
    minor: isize,
    patch: isize,
}

/// The oldest system with `MLComputeUnitsCPUAndNeuralEngine`, fp16 ML Program inputs and the
/// multi-array byte handlers: macOS 13 / iOS 16.
#[cfg(target_os = "macos")]
const MINIMUM_MAJOR: isize = 13;
#[cfg(target_os = "ios")]
const MINIMUM_MAJOR: isize = 16;

/// `Ok` when this system has every class and message this module sends; otherwise what is missing.
pub(crate) fn system_supported() -> Result<(), String> {
    let _pool = Pool::push();
    let info_class = class_named(c"NSProcessInfo")?;
    // SAFETY: `+processInfo` answers the shared, autoreleased instance; `-operatingSystemVersion`
    // (macOS 10.10) answers the struct by value.
    let version: OperatingSystemVersion = unsafe {
        let info: RawId = send(info_class, c"processInfo", ());
        send(info, c"operatingSystemVersion", ())
    };
    if version.major < MINIMUM_MAJOR {
        return Err(format!(
            "system version {}.{}.{}; {MINIMUM_MAJOR} is the minimum",
            version.major, version.minor, version.patch
        ));
    }
    for name in [
        c"MLModel",
        c"MLModelConfiguration",
        c"MLMultiArray",
        c"MLFeatureValue",
        c"MLDictionaryFeatureProvider",
    ] {
        class_named(name)?;
    }
    let array_class = class_named(c"MLMultiArray")?;
    for message in [c"getBytesWithHandler:", c"getMutableBytesWithHandler:"] {
        // SAFETY: `+instancesRespondToSelector:` takes a `SEL` and answers `BOOL`.
        let answers: bool = unsafe {
            send(
                array_class,
                c"instancesRespondToSelector:",
                (selector(message),),
            )
        };
        if !answers {
            return Err(format!("-[MLMultiArray {}]", message.to_string_lossy()));
        }
    }
    Ok(())
}

/// Compiles a `.mlmodel` or `.mlpackage` with `+[MLModel compileModelAtURL:error:]` and answers
/// the path of the compiled `.mlmodelc`, which Core ML places in a temporary directory the caller
/// then owns.
pub(crate) fn compile_model(path: &str) -> Result<String, String> {
    let _pool = Pool::push();
    let url = file_url(path)?;
    let class = class_named(c"MLModel")?;
    let mut error: RawId = ptr::null_mut();
    // SAFETY: `+compileModelAtURL:error:` takes an `NSURL` and an `NSError **`; it answers an
    // autoreleased URL or nil with an autoreleased error, both read inside this pool.
    let compiled: RawId =
        unsafe { send(class, c"compileModelAtURL:error:", (url, &raw mut error)) };
    if compiled.is_null() {
        return Err(describe_error(error, "the model did not compile"));
    }
    // SAFETY: `-[NSURL path]` answers an autoreleased `NSString`.
    let compiled_path = read_string(unsafe { send(compiled, c"path", ()) });
    if compiled_path.is_empty() {
        Err("the compiled model has no file path".to_owned())
    } else {
        Ok(compiled_path)
    }
}

/// `MLModel`.
pub(crate) struct MlModel(Object);

impl MlModel {
    /// Loads a compiled model with `units` (an `MLComputeUnits` raw value).
    pub(crate) fn load(path: &str, units: isize) -> Result<Self, String> {
        let _pool = Pool::push();
        let url = file_url(path)?;
        let configuration_class = class_named(c"MLModelConfiguration")?;
        // SAFETY: `+new` answers an owned configuration; `-setComputeUnits:` takes `NSInteger`.
        let configuration = unsafe { Object::owned(send(configuration_class, c"new", ())) }
            .ok_or_else(|| "MLModelConfiguration could not be created".to_owned())?;
        // SAFETY: as above; `units` is one of the four `MLComputeUnits` values of
        // `CoreMlComputeUnits`, all defined from macOS 13 / iOS 16, which the caller checked with
        // `system_supported`.
        unsafe { send::<_, ()>(configuration.raw(), c"setComputeUnits:", (units,)) };
        let class = class_named(c"MLModel")?;
        let mut error: RawId = ptr::null_mut();
        // SAFETY: `+modelWithContentsOfURL:configuration:error:` answers an autoreleased model or
        // nil with an autoreleased error, read inside this pool.
        let model = unsafe {
            Object::retained(send(
                class,
                c"modelWithContentsOfURL:configuration:error:",
                (url, configuration.raw(), &raw mut error),
            ))
        };
        model
            .map(Self)
            .ok_or_else(|| describe_error(error, "the model did not load"))
    }

    /// Runs one prediction with `input` bound to `input_name`, and answers the multi-array under
    /// `output_name`, or `Ok(None)` when the result has no multi-array of that name.
    pub(crate) fn predict(
        &self,
        input_name: &str,
        input: &MultiArray,
        output_name: &str,
    ) -> Result<Option<MultiArray>, String> {
        let _pool = Pool::push();
        let key = string(input_name)?;
        let value_class = class_named(c"MLFeatureValue")?;
        let dictionary_class = class_named(c"NSDictionary")?;
        let provider_class = class_named(c"MLDictionaryFeatureProvider")?;
        // SAFETY: `+featureValueWithMultiArray:` answers an autoreleased value;
        // `+dictionaryWithObject:forKey:` an autoreleased dictionary holding its own retains.
        let dictionary: RawId = unsafe {
            let value: RawId = send(
                value_class,
                c"featureValueWithMultiArray:",
                (input.0.raw(),),
            );
            if value.is_null() {
                return Err("no feature value for the input".to_owned());
            }
            send(
                dictionary_class,
                c"dictionaryWithObject:forKey:",
                (value, key.raw()),
            )
        };
        if dictionary.is_null() {
            return Err("no input dictionary".to_owned());
        }
        let mut error: RawId = ptr::null_mut();
        // SAFETY: `+alloc` then `-initWithDictionary:error:` answers an owned provider or nil with
        // an autoreleased error.
        let provider = unsafe {
            let allocated: RawId = send(provider_class, c"alloc", ());
            Object::owned(send(
                allocated,
                c"initWithDictionary:error:",
                (dictionary, &raw mut error),
            ))
        }
        .ok_or_else(|| describe_error(error, "no input feature provider"))?;
        let mut error: RawId = ptr::null_mut();
        // SAFETY: `-predictionFromFeatures:error:` takes an `id<MLFeatureProvider>` and answers an
        // autoreleased provider or nil with an autoreleased error.
        let result: RawId = unsafe {
            send(
                self.0.raw(),
                c"predictionFromFeatures:error:",
                (provider.raw(), &raw mut error),
            )
        };
        if result.is_null() {
            return Err(describe_error(error, "the prediction failed"));
        }
        let name = string(output_name)?;
        // SAFETY: `-featureValueForName:` answers an autoreleased value or nil; `-multiArrayValue`
        // answers the value's autoreleased multi-array or nil for another feature type.
        let array = unsafe {
            let value: RawId = send(result, c"featureValueForName:", (name.raw(),));
            if value.is_null() {
                return Ok(None);
            }
            Object::retained(send(value, c"multiArrayValue", ()))
        };
        Ok(array.map(MultiArray))
    }
}

/// `MLMultiArray`.
pub(crate) struct MultiArray(Object);

/// The literal of a stack block whose one captured word is `context`. `invoke` is the handler,
/// stored as a pointer because the two handlers have different signatures.
#[repr(C)]
struct BlockLiteral {
    isa: *const c_void,
    flags: c_int,
    reserved: c_int,
    invoke: *const c_void,
    descriptor: *const BlockDescriptor,
    context: *mut c_void,
}

/// A block descriptor with a type signature and no copy or dispose helpers.
#[repr(C)]
struct BlockDescriptor {
    reserved: c_ulong,
    size: c_ulong,
    signature: *const c_char,
}

// SAFETY: the descriptors are immutable statics whose one pointer is to a static C string.
unsafe impl Sync for BlockDescriptor {}

/// `void (^)(const void *bytes, NSInteger size)`.
static READ_DESCRIPTOR: BlockDescriptor = BlockDescriptor {
    reserved: 0,
    size: size_of::<BlockLiteral>() as c_ulong,
    signature: c"v24@?0r^v8q16".as_ptr(),
};

/// `void (^)(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides)`.
static WRITE_DESCRIPTOR: BlockDescriptor = BlockDescriptor {
    reserved: 0,
    size: size_of::<BlockLiteral>() as c_ulong,
    signature: c"v32@?0^v8q16@\"NSArray\"24".as_ptr(),
};

/// The handler of `getBytesWithHandler:`.
///
/// # Safety
///
/// `block` is a [`BlockLiteral`] built by [`MultiArray::read_bytes`], whose context points at a
/// live [`ReadCallback`]; `bytes` addresses `size` readable bytes for this call.
unsafe extern "C" fn read_handler(block: *mut BlockLiteral, bytes: *const c_void, size: isize) {
    // SAFETY: per the contract above.
    unsafe {
        let callback = &mut *(*block).context.cast::<ReadCallback<'_>>();
        let length = usize::try_from(size).unwrap_or(0);
        if bytes.is_null() || length == 0 {
            callback(&[]);
        } else {
            callback(std::slice::from_raw_parts(bytes.cast::<u8>(), length));
        }
    }
}

/// The handler of `getMutableBytesWithHandler:`.
///
/// # Safety
///
/// `block` is a [`BlockLiteral`] built by [`MultiArray::write_bytes`], whose context points at a
/// live [`WriteCallback`]; `bytes` addresses `size` writable bytes for this call, laid out by
/// `strides` (an `NSArray<NSNumber *>`, or nil).
unsafe extern "C" fn write_handler(
    block: *mut BlockLiteral,
    bytes: *mut c_void,
    size: isize,
    strides: RawId,
) {
    // SAFETY: per the contract above. Reading `strides` (`count`, `objectAtIndex:`,
    // `integerValue`) autoreleases nothing, so it needs no pool on whichever thread runs this.
    unsafe {
        let callback = &mut *(*block).context.cast::<WriteCallback<'_>>();
        let strides = read_integers(strides);
        let length = usize::try_from(size).unwrap_or(0);
        if bytes.is_null() || length == 0 {
            callback(&mut [], &strides);
        } else {
            callback(
                std::slice::from_raw_parts_mut(bytes.cast::<u8>(), length),
                &strides,
            );
        }
    }
}

/// What a read handler calls: the array's bytes.
type ReadCallback<'a> = &'a mut (dyn FnMut(&[u8]) + Send);
/// What a write handler calls: the array's bytes and the strides, in elements, Core ML gave with
/// them.
type WriteCallback<'a> = &'a mut (dyn FnMut(&mut [u8], &[isize]) + Send);

/// The integers of an `NSArray<NSNumber *>`. Called inside a [`Pool`].
fn read_integers(array: RawId) -> Vec<isize> {
    if array.is_null() {
        return Vec::new();
    }
    // SAFETY: `-count` answers `NSUInteger`; `-objectAtIndex:` an element below it, an `NSNumber`
    // here, whose `-integerValue` answers `NSInteger`.
    unsafe {
        let count: usize = send(array, c"count", ());
        (0..count)
            .map(|index| {
                let number: RawId = send(array, c"objectAtIndex:", (index,));
                send::<_, isize>(number, c"integerValue", ())
            })
            .collect()
    }
}

impl MultiArray {
    /// A new multi-array of `shape` and `data_type` (an `MLMultiArrayDataType` raw value), whose
    /// storage Core ML allocates.
    pub(crate) fn new(shape: &[usize], data_type: isize) -> Result<Self, String> {
        let _pool = Pool::push();
        let number_class = class_named(c"NSNumber")?;
        let array_class = class_named(c"NSArray")?;
        let multi_array_class = class_named(c"MLMultiArray")?;
        let numbers: Vec<RawId> = shape
            .iter()
            .map(|&size| {
                // SAFETY: `+numberWithUnsignedLong:` takes `unsigned long` and answers an
                // autoreleased number, alive until this pool drains.
                unsafe { send(number_class, c"numberWithUnsignedLong:", (size as c_ulong,)) }
            })
            .collect();
        if numbers.iter().any(|number| number.is_null()) {
            return Err("a shape number could not be created".to_owned());
        }
        // SAFETY: `+arrayWithObjects:count:` reads `count` object pointers and answers an
        // autoreleased array that retains them.
        let shape_array: RawId = unsafe {
            send(
                array_class,
                c"arrayWithObjects:count:",
                (numbers.as_ptr(), numbers.len()),
            )
        };
        if shape_array.is_null() {
            return Err("the shape array could not be created".to_owned());
        }
        let mut error: RawId = ptr::null_mut();
        // SAFETY: `+alloc` then `-initWithShape:dataType:error:` (shape `NSArray`, `NSInteger`,
        // `NSError **`) answers an owned array or nil with an autoreleased error.
        unsafe {
            let allocated: RawId = send(multi_array_class, c"alloc", ());
            Object::owned(send(
                allocated,
                c"initWithShape:dataType:error:",
                (shape_array, data_type, &raw mut error),
            ))
        }
        .map(Self)
        .ok_or_else(|| describe_error(error, "the multi-array was not created"))
    }

    pub(crate) fn shape(&self) -> Vec<isize> {
        let _pool = Pool::push();
        // SAFETY: `-shape` answers an autoreleased `NSArray<NSNumber *>`.
        read_integers(unsafe { send(self.0.raw(), c"shape", ()) })
    }

    /// The stride of each dimension, in elements.
    pub(crate) fn strides(&self) -> Vec<isize> {
        let _pool = Pool::push();
        // SAFETY: `-strides` answers an autoreleased `NSArray<NSNumber *>`.
        read_integers(unsafe { send(self.0.raw(), c"strides", ()) })
    }

    /// The `MLMultiArrayDataType` raw value.
    pub(crate) fn data_type(&self) -> isize {
        // SAFETY: `-dataType` answers `MLMultiArrayDataType`, an `NSInteger`.
        unsafe { send(self.0.raw(), c"dataType", ()) }
    }

    /// Calls `read` with the array's storage; answers whether Core ML called the handler.
    pub(crate) fn read_bytes(&self, mut read: impl FnMut(&[u8]) + Send) -> bool {
        let _pool = Pool::push();
        let mut called = false;
        let mut callback = |bytes: &[u8]| {
            called = true;
            read(bytes);
        };
        let mut callback: ReadCallback<'_> = &mut callback;
        let invoke: unsafe extern "C" fn(*mut BlockLiteral, *const c_void, isize) = read_handler;
        let mut block = BlockLiteral {
            // The address of the stack-block class; taking it reads nothing.
            isa: (&raw const _NSConcreteStackBlock).cast(),
            flags: BLOCK_HAS_SIGNATURE,
            reserved: 0,
            invoke: invoke as *const c_void,
            descriptor: &raw const READ_DESCRIPTOR,
            context: (&raw mut callback).cast(),
        };
        // SAFETY: `-getBytesWithHandler:` takes an `NS_NOESCAPE` block and calls it before
        // returning, so the closure, its captures and `block` on this frame outlive every call. A
        // copy Core ML might make is a byte copy (no copy helpers) under the same contract.
        unsafe {
            send::<_, ()>(
                self.0.raw(),
                c"getBytesWithHandler:",
                ((&raw mut block).cast::<c_void>(),),
            );
        }
        called
    }

    /// Calls `write` with the array's storage and the strides Core ML gave with it; answers
    /// whether Core ML called the handler.
    pub(crate) fn write_bytes(
        &mut self,
        mut write: impl FnMut(&mut [u8], &[isize]) + Send,
    ) -> bool {
        let _pool = Pool::push();
        let mut called = false;
        let mut callback = |bytes: &mut [u8], strides: &[isize]| {
            called = true;
            write(bytes, strides);
        };
        let mut callback: WriteCallback<'_> = &mut callback;
        let invoke: unsafe extern "C" fn(*mut BlockLiteral, *mut c_void, isize, RawId) =
            write_handler;
        let mut block = BlockLiteral {
            isa: (&raw const _NSConcreteStackBlock).cast(),
            flags: BLOCK_HAS_SIGNATURE,
            reserved: 0,
            invoke: invoke as *const c_void,
            descriptor: &raw const WRITE_DESCRIPTOR,
            context: (&raw mut callback).cast(),
        };
        // SAFETY: as in `read_bytes`; `&mut self` excludes any other view of the storage.
        unsafe {
            send::<_, ()>(
                self.0.raw(),
                c"getMutableBytesWithHandler:",
                ((&raw mut block).cast::<c_void>(),),
            );
        }
        called
    }
}
