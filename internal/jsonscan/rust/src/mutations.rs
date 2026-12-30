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

fn quote_string(out: &mut Output<'_>, name: &[u8], html: bool) {
    out.write(b"\"");
    let mut at = 0;
    while at < name.len() {
        let start = at;
        while at < name.len()
            && (0x20..0x80).contains(&name[at])
            && !matches!(name[at], b'"' | b'\\')
            && !(html && matches!(name[at], b'<' | b'>' | b'&'))
        {
            at += 1;
        }
        out.write(&name[start..at]);
        let Some(&byte) = name.get(at) else { break };
        at += 1;
        match byte {
            b'"' => out.write(b"\\\""),
            b'\\' => out.write(b"\\\\"),
            8 => out.write(b"\\b"),
            9 => out.write(b"\\t"),
            10 => out.write(b"\\n"),
            12 => out.write(b"\\f"),
            13 => out.write(b"\\r"),
            0..=31 | b'<' | b'>' | b'&' => {
                let hex = b"0123456789abcdef";
                out.write(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    hex[usize::from(byte >> 4)],
                    hex[usize::from(byte & 15)],
                ]);
            }
            _ => {
                let (decoded, width) = super::utf8_char(&name[at - 1..]);
                if decoded.is_some() {
                    match decoded {
                        Some('\u{2028}') if html => out.write(b"\\u2028"),
                        Some('\u{2029}') if html => out.write(b"\\u2029"),
                        _ => out.write(&name[at - 1..at - 1 + width]),
                    }
                    at += width - 1;
                } else {
                    out.write("\u{fffd}".as_bytes());
                }
            }
        }
    }
    out.write(b"\"");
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
            max_depth: super::MAX_DEPTH,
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

#[unsafe(no_mangle)]
unsafe extern "C" fn jsonscan_splice(
    body: Bytes,
    offset: usize,
    end: usize,
    packed: Bytes,
    lengths: *const usize,
    count: usize,
    output: *mut u8,
    capacity: usize,
) -> isize {
    ffi_boundary(|| {
        let body = unsafe { body.get() };
        let packed = unsafe { packed.get() };
        let lengths = if count == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(lengths, count) }
        };
        let mut out = Output {
            bytes: unsafe { slice::from_raw_parts_mut(output, capacity) },
            at: 0,
        };
        out.write(&body[..offset]);
        out.write(b"[");
        let mut at = 0;
        let mut flags = 0;
        for (index, length) in lengths.iter().enumerate() {
            if index > 0 {
                out.write(b",");
            }
            let element = &packed[at..at + length];
            let Some(element_flags) = super::fragment_flags(element, 2) else {
                return -1;
            };
            flags |= element_flags;
            out.write(element);
            at += length;
        }
        out.write(b"]");
        out.write(&body[end..]);
        isize::from(flags)
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn jsonscan_replace(
    body: Bytes,
    start: usize,
    end: usize,
    replacement: Bytes,
    output: *mut u8,
    capacity: usize,
) -> isize {
    ffi_boundary(|| {
        let body = unsafe { body.get() };
        let replacement = unsafe { replacement.get() };
        let Some(flags) = super::fragment_flags(replacement, 1) else {
            return -1;
        };
        let mut out = Output {
            bytes: unsafe { slice::from_raw_parts_mut(output, capacity) },
            at: 0,
        };
        out.write(&body[..start]);
        out.write(replacement);
        out.write(&body[end..]);
        isize::from(flags)
    })
}

#[cfg(test)]
#[test]
fn replace_reports_panic_and_next_call_succeeds() {
    fn bytes(data: &[u8]) -> Bytes {
        Bytes {
            data: data.as_ptr(),
            len: data.len(),
        }
    }

    let mut output = [0; 3];
    let mut replace = |start, end, raw: &[u8]| unsafe {
        jsonscan_replace(
            bytes(b"[0]"),
            start,
            end,
            bytes(raw),
            output.as_mut_ptr(),
            output.len(),
        )
    };
    assert_eq!(replace(4, 4, b"1"), crate::FFI_PANIC);
    assert_eq!(replace(1, 2, b"?"), -1);
    assert_eq!(replace(1, 2, b"1"), 0);
    assert_eq!(&output, b"[1]");
}

fn safe_ascii_escape(digits: &[u8]) -> Option<u8> {
    if !digits.starts_with(b"00") {
        return None;
    }
    let byte = super::hex_quad(digits) as u8;
    (matches!(byte, 0x20..=0x7e) && !matches!(byte, b'"' | b'&' | b'\'' | b'<' | b'>' | b'\\'))
        .then_some(byte)
}

// Input has already been validated. Return the required length even if
// replacing malformed bytes grows the result beyond the caller's buffer.
#[unsafe(no_mangle)]
unsafe extern "C" fn jsonscan_normalize(
    body: Bytes,
    output: *mut u8,
    capacity: usize,
    changed: *mut bool,
) -> isize {
    ffi_boundary(|| {
        let body = unsafe { body.get() };
        let output = unsafe { slice::from_raw_parts_mut(output, capacity) };
        let mut size = 0;
        let mut emit = |bytes: &[u8]| {
            if let Some(dst) = output.get_mut(size..size + bytes.len()) {
                dst.copy_from_slice(bytes);
            }
            size += bytes.len();
        };
        let mut modified = false;
        let mut at = 0;
        while at < body.len() {
            let start = at;
            while at < body.len() && body[at].is_ascii() && body[at] != b'\\' {
                at += 1;
            }
            emit(&body[start..at]);
            let Some(&byte) = body.get(at) else { break };
            if byte == b'\\' {
                if body[at + 1] == b'u'
                    && let Some(decoded) = safe_ascii_escape(&body[at + 2..at + 6])
                {
                    emit(&[decoded]);
                    at += 6;
                    modified = true;
                    continue;
                }
                emit(&body[at..at + 2]);
                at += 2;
            } else {
                let (decoded, width) = super::utf8_char(&body[at..]);
                if decoded.is_some() {
                    emit(&body[at..at + width]);
                    at += width;
                } else {
                    emit("\u{fffd}".as_bytes());
                    at += 1;
                    modified = true;
                }
            }
        }
        unsafe { *changed = modified };
        isize::try_from(size).expect("normalized size fits ptrdiff_t")
    })
}

mod typed {
    use super::{Bytes, Output, ffi_boundary, quote_string};
    use crate::{MAX_DEPTH, Mode, Scanner, Span, scan};
    use std::{fmt, fmt::Write, slice, str};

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
                max_depth: MAX_DEPTH,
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

    impl fmt::Write for Output<'_> {
        fn write_str(&mut self, value: &str) -> fmt::Result {
            self.write(value.as_bytes());
            Ok(())
        }
    }

    #[unsafe(no_mangle)]
    unsafe extern "C" fn jsonscan_struct_encode(
        names: Bytes,
        strings: Bytes,
        fields: *const Field,
        values: *const Value,
        count: usize,
        omit: u32,
        output: *mut u8,
        capacity: usize,
    ) -> isize {
        ffi_boundary(|| {
            let names = unsafe { names.get() };
            let strings = unsafe { strings.get() };
            let fields = unsafe { slice::from_raw_parts(fields, count) };
            let values = unsafe { slice::from_raw_parts(values, count) };
            let mut out = Output {
                bytes: unsafe { slice::from_raw_parts_mut(output, capacity) },
                at: 0,
            };
            out.write(b"{");
            for (index, (field, value)) in fields.iter().zip(values).enumerate() {
                if omit & (1 << index) != 0 {
                    continue;
                }
                if out.at > 1 {
                    out.write(b",");
                }
                quote_string(&mut out, &names[field.start..field.end], true);
                out.write(b":");
                match field.kind {
                    STRING => quote_string(&mut out, &strings[value.start..value.end], true),
                    BOOL => out.write(if value.bits == 0 { b"false" } else { b"true" }),
                    SIGNED => write!(&mut out, "{}", value.bits as i64).unwrap(),
                    UNSIGNED => write!(&mut out, "{}", value.bits).unwrap(),
                    _ => unreachable!("the Go encoder checks field kinds"),
                }
            }
            out.write(b"}");
            out.at as isize
        })
    }
}
