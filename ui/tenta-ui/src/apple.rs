// =============================================================================
// File: apple.rs
// Description: Apple GPU power and temperature without root (IOReport energy counters, HID sensors).
// Example: let mut sensors = Sensors::new(); let reading = sensors.read();
// =============================================================================

//! `powermetrics` needs root, but the same counters are readable by any user: IOReport's "Energy
//! Model" group carries cumulative GPU energy (power is its delta over time), and the HID event
//! system exposes the die temperature sensors. Both are system libraries without public headers, so
//! this is a small hand-written binding. Every failure is `None`: a Mac whose sensors are named
//! differently shows "not available", never a wrong number.

#![cfg(target_os = "macos")]
#![allow(non_snake_case, non_upper_case_globals, clippy::missing_safety_doc)]

use std::ffi::{CStr, CString, c_char, c_void};
use std::time::Instant;

use core_foundation_sys::array::{CFArrayGetCount, CFArrayGetValueAtIndex, CFArrayRef};
use core_foundation_sys::base::{CFAllocatorRef, CFGetTypeID, CFRelease, CFTypeRef, kCFAllocatorDefault};
use core_foundation_sys::dictionary::{CFDictionaryCreate, CFDictionaryGetValue, CFDictionaryRef, CFMutableDictionaryRef, kCFTypeDictionaryKeyCallBacks, kCFTypeDictionaryValueCallBacks};
use core_foundation_sys::number::{CFNumberCreate, kCFNumberSInt32Type};
use core_foundation_sys::string::{CFStringCreateWithCString, CFStringGetCString, CFStringGetTypeID, CFStringRef, kCFStringEncodingUTF8};

#[link(name = "IOReport", kind = "dylib")]
unsafe extern "C" {
    fn IOReportCopyChannelsInGroup(group: CFStringRef, subgroup: CFStringRef, c: u64, d: u64, e: u64) -> CFMutableDictionaryRef;
    fn IOReportCreateSubscription(a: *const c_void, desired: CFMutableDictionaryRef, subbed: *mut CFMutableDictionaryRef, channel_id: u64, b: CFTypeRef) -> *const c_void;
    fn IOReportCreateSamples(sub: *const c_void, subbed: CFMutableDictionaryRef, a: CFTypeRef) -> CFDictionaryRef;
    fn IOReportCreateSamplesDelta(prev: CFDictionaryRef, cur: CFDictionaryRef, a: CFTypeRef) -> CFDictionaryRef;
    fn IOReportChannelGetChannelName(item: CFDictionaryRef) -> CFStringRef;
    fn IOReportChannelGetUnitLabel(item: CFDictionaryRef) -> CFStringRef;
    fn IOReportSimpleGetIntegerValue(item: CFDictionaryRef, a: i32) -> i64;
}

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOHIDEventSystemClientCreate(allocator: CFAllocatorRef) -> *const c_void;
    fn IOHIDEventSystemClientSetMatching(client: *const c_void, matching: CFDictionaryRef) -> i32;
    fn IOHIDEventSystemClientCopyServices(client: *const c_void) -> CFArrayRef;
    fn IOHIDServiceClientCopyProperty(service: *const c_void, key: CFStringRef) -> CFTypeRef;
    fn IOHIDServiceClientCopyEvent(service: *const c_void, kind: i64, a: i32, b: i64) -> CFTypeRef;
    fn IOHIDEventGetFloatValue(event: CFTypeRef, field: i32) -> f64;
}

const TEMPERATURE_EVENT: i64 = 15;

unsafe fn cfstr(s: &str) -> CFStringRef {
    let c = CString::new(s).expect("no NUL in literals");
    unsafe { CFStringCreateWithCString(kCFAllocatorDefault, c.as_ptr(), kCFStringEncodingUTF8) }
}

unsafe fn to_string(s: CFTypeRef) -> Option<String> {
    if s.is_null() || unsafe { CFGetTypeID(s) } != unsafe { CFStringGetTypeID() } {
        return None;
    }
    let mut buf = [0 as c_char; 256];
    let ok = unsafe { CFStringGetCString(s as CFStringRef, buf.as_mut_ptr(), buf.len() as _, kCFStringEncodingUTF8) };
    (ok != 0).then(|| unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned())
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Reading {
    pub gpu_power_w: Option<f64>,
    pub gpu_temp_c: Option<f64>,
    /// "GPU" when a sensor is named for the GPU, "SoC die" when only the whole chip's die sensors exist.
    pub temp_scope: &'static str,
}

/// Joules per count for an IOReport unit label.
fn joules_per_unit(label: &str) -> Option<f64> {
    Some(match label.trim() {
        "mJ" => 1e-3,
        "uJ" | "µJ" => 1e-6,
        "nJ" => 1e-9,
        "J" => 1.0,
        _ => return None,
    })
}

pub struct Sensors {
    subscription: *const c_void,
    subscribed: CFMutableDictionaryRef,
    previous: CFDictionaryRef,
    previous_at: Instant,
    hid: *const c_void,
}

impl Sensors {
    pub fn new() -> Self {
        unsafe {
            let (group, mut subscribed): (CFStringRef, CFMutableDictionaryRef) = (cfstr("Energy Model"), std::ptr::null_mut());
            let channels = IOReportCopyChannelsInGroup(group, std::ptr::null(), 0, 0, 0);
            CFRelease(group as CFTypeRef);
            let subscription = if channels.is_null() { std::ptr::null() } else { IOReportCreateSubscription(std::ptr::null(), channels, &mut subscribed, 0, std::ptr::null()) };
            let previous = if subscription.is_null() { std::ptr::null() } else { IOReportCreateSamples(subscription, subscribed, std::ptr::null()) };
            if !channels.is_null() {
                CFRelease(channels as CFTypeRef);
            }

            let hid = IOHIDEventSystemClientCreate(kCFAllocatorDefault);
            if !hid.is_null() {
                // Vendor usage page 0xff00, usage 5: the temperature sensors.
                let number = |n: i32| CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &n as *const i32 as *const c_void);
                let (k1, k2, v1, v2) = (cfstr("PrimaryUsagePage"), cfstr("PrimaryUsage"), number(0xff00), number(5));
                let keys = [k1 as *const c_void, k2 as *const c_void];
                let values = [v1 as *const c_void, v2 as *const c_void];
                let matching = CFDictionaryCreate(kCFAllocatorDefault, keys.as_ptr(), values.as_ptr(), 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
                IOHIDEventSystemClientSetMatching(hid, matching);
                for object in [k1 as CFTypeRef, k2 as CFTypeRef, v1 as CFTypeRef, v2 as CFTypeRef, matching as CFTypeRef] {
                    CFRelease(object);
                }
            }
            Sensors { subscription, subscribed, previous, previous_at: Instant::now(), hid }
        }
    }

    /// GPU power since the previous call (None on the first) and the hottest GPU temperature sensor.
    pub fn read(&mut self) -> Reading {
        let (temp, scope) = self.temperature();
        Reading { gpu_power_w: self.power(), gpu_temp_c: temp, temp_scope: scope }
    }

    fn power(&mut self) -> Option<f64> {
        if self.subscription.is_null() || self.previous.is_null() {
            return None;
        }
        unsafe {
            let now = IOReportCreateSamples(self.subscription, self.subscribed, std::ptr::null());
            if now.is_null() {
                return None;
            }
            let seconds = self.previous_at.elapsed().as_secs_f64();
            let delta = IOReportCreateSamplesDelta(self.previous, now, std::ptr::null());
            CFRelease(self.previous as CFTypeRef);
            self.previous = now;
            self.previous_at = Instant::now();
            if delta.is_null() || seconds <= 0.0 {
                return None;
            }
            let key = cfstr("IOReportChannels");
            let list = CFDictionaryGetValue(delta, key as *const c_void) as CFArrayRef;
            CFRelease(key as CFTypeRef);
            let mut joules = None::<f64>;
            if !list.is_null() {
                for i in 0..CFArrayGetCount(list) {
                    let item = CFArrayGetValueAtIndex(list, i) as CFDictionaryRef;
                    if to_string(IOReportChannelGetChannelName(item) as CFTypeRef).as_deref() != Some("GPU Energy") {
                        continue;
                    }
                    let Some(per) = to_string(IOReportChannelGetUnitLabel(item) as CFTypeRef).as_deref().and_then(joules_per_unit) else { continue };
                    *joules.get_or_insert(0.0) += IOReportSimpleGetIntegerValue(item, 0) as f64 * per;
                }
            }
            CFRelease(delta as CFTypeRef);
            joules.map(|j| j / seconds)
        }
    }

    /// The hottest sensor named for the GPU; failing that, the hottest die sensor of the whole SoC
    /// (the GPU shares the die, and this is said out loud rather than passed off as a GPU reading).
    fn temperature(&self) -> (Option<f64>, &'static str) {
        let sensors = all_temperatures_of(self.hid);
        let hottest = |pick: &dyn Fn(&str) -> bool| sensors.iter().filter(|(n, v)| pick(&n.to_ascii_lowercase()) && *v > 0.0 && *v < 150.0).map(|(_, v)| *v).fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.max(v))));
        match hottest(&|n| n.contains("gpu")) {
            Some(t) => (Some(t), "GPU"),
            None => (hottest(&|n| n.contains("tdie")), "SoC die"),
        }
    }
}

/// Every HID temperature sensor as `(name, °C)`, for diagnosing a Mac whose GPU sensors are named differently.
pub fn all_temperatures() -> Vec<(String, f64)> {
    all_temperatures_of(Sensors::new().hid)
}

fn all_temperatures_of(hid: *const c_void) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    if hid.is_null() {
        return out;
    }
    unsafe {
        let services = IOHIDEventSystemClientCopyServices(hid);
        if services.is_null() {
            return out;
        }
        let product = cfstr("Product");
        for i in 0..CFArrayGetCount(services) {
            let service = CFArrayGetValueAtIndex(services, i);
            let name_ref = IOHIDServiceClientCopyProperty(service, product);
            let name = to_string(name_ref).unwrap_or_default();
            if !name_ref.is_null() {
                CFRelease(name_ref);
            }
            let event = IOHIDServiceClientCopyEvent(service, TEMPERATURE_EVENT, 0, 0);
            if !event.is_null() {
                out.push((name, IOHIDEventGetFloatValue(event, (TEMPERATURE_EVENT << 16) as i32)));
                CFRelease(event);
            }
        }
        CFRelease(product as CFTypeRef);
        CFRelease(services as CFTypeRef);
    }
    out
}

impl Default for Sensors {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_units_convert_to_joules() {
        assert_eq!(joules_per_unit("mJ"), Some(1e-3));
        assert_eq!(joules_per_unit("nJ"), Some(1e-9));
        assert_eq!(joules_per_unit("furlongs"), None);
    }

    /// Reads the real sensors of the Mac the tests run on: a plausible wattage and temperature if
    /// this machine exposes the channels at all, and nothing otherwise.
    #[test]
    fn the_real_sensors_answer_without_root_or_say_nothing() {
        let mut sensors = Sensors::new();
        std::thread::sleep(std::time::Duration::from_millis(600));
        let reading = sensors.read();
        eprintln!("apple sensors: {reading:?}");
        eprintln!("all temperature sensors: {:?}", all_temperatures());
        if let Some(w) = reading.gpu_power_w {
            assert!((0.0..1000.0).contains(&w), "{w}");
        }
        if let Some(t) = reading.gpu_temp_c {
            assert!((0.0..150.0).contains(&t), "{t}");
        }
    }
}
