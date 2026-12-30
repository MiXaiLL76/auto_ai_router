use crate::ffi_boundary;
use std::slice;

#[repr(C)]
pub struct Bytes {
    data: *const u8,
    len: usize,
}

impl Bytes {
    // All buffers are borrowed for a single call, with any indirectly
    // referenced Go allocation pinned by the caller.
    unsafe fn get(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.data, self.len) }
        }
    }
}

struct Output<'a> {
    bytes: &'a mut [u8],
    at: usize,
}

impl Output<'_> {
    fn write(&mut self, data: &[u8]) {
        let end = self.at + data.len();
        self.bytes[self.at..end].copy_from_slice(data);
        self.at = end;
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn jsonscan_decode_string(
    input: Bytes,
    output: *mut u8,
    capacity: usize,
) -> isize {
    ffi_boundary(|| {
        let input = unsafe { input.get() };
        let mut scanner = super::Scanner {
            input,
            at: 0,
            escaped_ascii: false,
            check_float: false,
            track_float: false,
            wide_number: false,
        };
        if scanner.string().is_none() {
            return -1;
        }
        let end = scanner.at - 1;
        scanner.space();
        if scanner.at != input.len() {
            return -1;
        }
        let mut out = Output {
            bytes: unsafe { slice::from_raw_parts_mut(output, capacity) },
            at: 0,
        };
        super::decode_string_body(&input[1..end], |decoded| {
            out.write(decoded);
            true
        });
        out.at as isize
    })
}

fn escaped_ascii(input: &[u8]) -> bool {
    memchr::memchr_iter(b'\\', input).any(|at| {
        input
            .get(at + 1..at + 5)
            .is_some_and(|tail| tail.starts_with(b"u00") && matches!(tail[3], b'2'..=b'7'))
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn jsonscan_escaped_ascii(input: Bytes) -> isize {
    ffi_boundary(|| isize::from(escaped_ascii(unsafe { input.get() })))
}

#[cfg(test)]
#[test]
fn decode_string_reports_panic_and_next_call_succeeds() {
    let mut out = [0; 2];
    let mut decode = |raw: &[u8], capacity| unsafe {
        jsonscan_decode_string(
            Bytes {
                data: raw.as_ptr(),
                len: raw.len(),
            },
            out.as_mut_ptr(),
            capacity,
        )
    };
    assert_eq!(decode(br#""ok""#, 1), crate::FFI_PANIC);
    assert_eq!(decode(br#""invalid"#, 2), -1);
    assert_eq!(decode(br#""ok""#, 2), 2);
    assert_eq!(&out, b"ok");
}

mod typed {
    use super::{Bytes, ffi_boundary};
    use crate::{Mode, Scanner, Span, scan};
    use std::{slice, str};

    const STRING: u8 = 1;
    const BOOL: u8 = 2;
    const SIGNED: u8 = 3;
    const UNSIGNED: u8 = 4;
    const FLOAT32: u8 = 5;
    const FLOAT64: u8 = 6;
    const RAW: u8 = 7;

    #[repr(C)]
    pub struct Field {
        start: usize,
        end: usize,
        kind: u8,
    }

    #[derive(Default)]
    #[repr(C)]
    pub struct Value {
        start: usize,
        end: usize,
        bits: u64,
    }

    fn scalar(kind: u8, raw: &[u8]) -> Option<u64> {
        match kind {
            RAW => Some(0),
            STRING if raw[0] == b'"' => Some(0),
            BOOL => match raw {
                b"true" => Some(1),
                b"false" => Some(0),
                _ => None,
            },
            SIGNED => str::from_utf8(raw)
                .ok()?
                .parse::<i64>()
                .ok()
                .map(|n| n as u64),
            UNSIGNED => str::from_utf8(raw).ok()?.parse::<u64>().ok(),
            FLOAT32 => {
                let value = str::from_utf8(raw).ok()?.parse::<f32>().ok()?;
                value.is_finite().then_some(f64::from(value).to_bits())
            }
            FLOAT64 => {
                let value = str::from_utf8(raw).ok()?.parse::<f64>().ok()?;
                value.is_finite().then_some(value.to_bits())
            }
            _ => None,
        }
    }

    #[unsafe(no_mangle)]
    unsafe extern "C" fn jsonscan_struct_decode(
        body: Bytes,
        names: Bytes,
        fields: *const Field,
        count: usize,
        values: *mut Value,
    ) -> isize {
        ffi_boundary(|| {
            let body = unsafe { body.get() };
            let names = unsafe { names.get() };
            let fields = unsafe { slice::from_raw_parts(fields, count) };
            let values = unsafe { slice::from_raw_parts_mut(values, count) };
            let mut spans = [Span::default(); 32];
            let mut scanner = Scanner {
                input: body,
                at: 0,
                escaped_ascii: false,
                check_float: false,
                track_float: false,
                wide_number: false,
            };
            let Some(count) = scan(&mut scanner, Mode::Top, &[], &mut spans) else {
                return 0;
            };
            let Some(spans) = spans.get(..count) else {
                return 0;
            };
            let mut seen: u32 = 0;
            for span in spans {
                let name = &body[span.name_start + 1..span.name_end - 1];
                // Let Go handle escaped names and Unicode simple case folding.
                if span.escaped != 0 || !name.is_ascii() {
                    return 0;
                }
                let find = |fold| {
                    fields.iter().position(|field| {
                        let key = &names[field.start..field.end];
                        if fold {
                            key.eq_ignore_ascii_case(name)
                        } else {
                            key == name
                        }
                    })
                };
                let Some(index) = find(false).or_else(|| find(true)) else {
                    continue;
                };
                let bit = 1 << index;
                if seen & bit != 0 {
                    return 0;
                }
                seen |= bit;
                let raw = &body[span.start..span.end];
                let kind = fields[index].kind;
                if kind != RAW && raw == b"null" {
                    continue;
                }
                let Some(bits) = scalar(kind, raw) else {
                    return 0;
                };
                values[index] = Value {
                    start: span.start,
                    end: span.end,
                    bits,
                };
            }
            1
        })
    }
}
