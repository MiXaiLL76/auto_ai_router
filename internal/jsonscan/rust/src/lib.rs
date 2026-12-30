#[cfg(not(panic = "unwind"))]
compile_error!("jsonscan requires panic=unwind to contain panics at the Go FFI boundary");

use std::{panic, slice, str};

const FFI_PANIC: isize = -2;

// A panic must never unwind into Go. A separate status lets Go surface an
// internal failure through its own recovery path instead of treating the
// input as invalid JSON or consuming a partially written output buffer.
fn ffi_boundary(operation: impl FnOnce() -> isize + panic::UnwindSafe) -> isize {
    match panic::catch_unwind(operation) {
        Ok(status) => status,
        Err(payload) => {
            // Bounds checks and ordinary panic! calls use these payloads.
            // Dropping an arbitrary custom payload can itself panic.
            if payload.is::<String>() || payload.is::<&'static str>() {
                drop(payload);
            } else {
                std::mem::forget(payload);
            }
            FFI_PANIC
        }
    }
}

const MAX_DEPTH: usize = 10_000;

// x86-64 guarantees SSE2. Unsigned saturating subtraction identifies
// control bytes without rejecting the high bytes of UTF-8 or malformed input.
#[cfg(target_arch = "x86_64")]
fn plain_prefix(input: &[u8]) -> usize {
    use std::arch::x86_64::*;

    let mut at = 0;
    while let Some(block) = input.get(at..at + 16) {
        // The slice bounds check above covers the full unaligned load.
        let mask = unsafe {
            let bytes = _mm_loadu_si128(block.as_ptr().cast());
            let quotes = _mm_cmpeq_epi8(bytes, _mm_set1_epi8(b'"' as i8));
            let slashes = _mm_cmpeq_epi8(bytes, _mm_set1_epi8(b'\\' as i8));
            let control =
                _mm_cmpeq_epi8(_mm_subs_epu8(bytes, _mm_set1_epi8(31)), _mm_setzero_si128());
            _mm_movemask_epi8(_mm_or_si128(control, _mm_or_si128(quotes, slashes)))
        };
        if mask != 0 {
            return at + mask.trailing_zeros() as usize;
        }
        at += 16;
    }
    at + plain_prefix_scalar(&input[at..])
}

#[cfg(not(target_arch = "x86_64"))]
fn plain_prefix(input: &[u8]) -> usize {
    plain_prefix_scalar(input)
}

fn plain_prefix_scalar(input: &[u8]) -> usize {
    input
        .iter()
        .take_while(|&&byte| byte >= 32 && byte != b'"' && byte != b'\\')
        .count()
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Span {
    start: usize,
    end: usize,
    name_start: usize,
    name_end: usize,
    escaped: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Top,
    Array,
    ArrayMembers,
    Find,
    Validate,
    Decode,
    Items,
}

struct Frame {
    start: usize,
    close: u8,
    names_base: usize,
    parent_member: Span,
    matched: Span,
    search: bool,
}

struct Scanner<'a> {
    input: &'a [u8],
    at: usize,
    escaped_ascii: bool,
    check_float: bool,
    track_float: bool,
    wide_number: bool,
    max_depth: usize,
}

impl Scanner<'_> {
    fn flags(&self) -> u8 {
        u8::from(self.escaped_ascii) | (u8::from(self.wide_number) << 1)
    }

    fn peek(&self) -> u8 {
        self.input.get(self.at).copied().unwrap_or(0)
    }

    fn space(&mut self) {
        while matches!(self.peek(), b' ' | b'\t' | b'\n' | b'\r') {
            self.at += 1;
        }
    }

    fn take(&mut self, byte: u8) -> bool {
        if self.peek() != byte {
            return false;
        }
        self.at += 1;
        true
    }

    fn string(&mut self) -> Option<Span> {
        let start = self.at;
        if !self.take(b'"') {
            return None;
        }
        let mut escaped = 0;
        loop {
            self.at += plain_prefix(&self.input[self.at..]);
            match *self.input.get(self.at)? {
                b'"' => {
                    self.at += 1;
                    return Some(Span {
                        name_start: start,
                        name_end: self.at,
                        escaped,
                        ..Span::default()
                    });
                }
                b'\\' => {
                    escaped = 1;
                    self.at += 1;
                    match self.peek() {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => self.at += 1,
                        b'u' => {
                            let digits = self.input.get(self.at + 1..self.at + 5)?;
                            if !digits.iter().all(u8::is_ascii_hexdigit) {
                                return None;
                            }
                            self.escaped_ascii |=
                                digits.starts_with(b"00") && matches!(digits[2], b'2'..=b'7');
                            self.at += 5;
                        }
                        _ => return None,
                    }
                }
                0..=31 => return None,
                _ => self.at += 1,
            }
        }
    }

    fn digits(&mut self) -> bool {
        let start = self.at;
        while self.peek().is_ascii_digit() {
            self.at += 1;
        }
        self.at != start
    }

    fn number(&mut self) -> bool {
        let start = self.at;
        self.take(b'-');
        if !self.take(b'0') && !self.digits() {
            return false;
        }
        if self.take(b'.') && !self.digits() {
            return false;
        }
        let exponent = self.take(b'e') || self.take(b'E');
        if exponent {
            if !self.take(b'+') {
                self.take(b'-');
            }
            if !self.digits() {
                return false;
            }
        }
        if (self.check_float || self.track_float && !self.wide_number)
            && (exponent || self.at - start >= 300)
        {
            self.wide_number = !str::from_utf8(&self.input[start..self.at])
                .ok()
                .and_then(|value| value.parse::<f64>().ok())
                .is_some_and(f64::is_finite);
        }
        !self.check_float || !self.wide_number
    }

    fn scalar(&mut self) -> bool {
        let literal: &[u8] = match self.peek() {
            b'"' => return self.string().is_some(),
            b'-' | b'0'..=b'9' => return self.number(),
            b't' => b"true",
            b'f' => b"false",
            b'n' => b"null",
            _ => return false,
        };
        if !self.input[self.at..].starts_with(literal) {
            return false;
        }
        self.at += literal.len();
        true
    }
}

// Decode only escaped names used in array member lookup. Unescaped names
// are compared bytewise by the Go API, including malformed UTF-8.
fn matches_name(raw: &[u8], escaped: usize, key: &[u8]) -> bool {
    if escaped == 0 {
        return raw == key;
    }
    let mut remainder = key;
    decode_string_body(raw, |decoded| {
        if let Some(left) = remainder.strip_prefix(decoded) {
            remainder = left;
            true
        } else {
            false
        }
    }) && remainder.is_empty()
}

fn decode_string_body(raw: &[u8], mut emit: impl FnMut(&[u8]) -> bool) -> bool {
    let mut at = 0;
    while at < raw.len() {
        let ch = if raw[at] == b'\\' {
            let escape = raw[at + 1];
            at += 2;
            match escape {
                b'b' => '\u{8}',
                b'f' => '\u{c}',
                b'n' => '\n',
                b'r' => '\r',
                b't' => '\t',
                b'u' => {
                    let mut code = hex_quad(&raw[at..at + 4]);
                    at += 4;
                    if (0xd800..=0xdbff).contains(&code) && raw[at..].starts_with(b"\\u") {
                        let low = hex_quad(&raw[at + 2..at + 6]);
                        if (0xdc00..=0xdfff).contains(&low) {
                            code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
                            at += 6;
                        }
                    }
                    char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER)
                }
                _ => char::from(escape),
            }
        } else {
            // Go replaces each malformed byte separately.
            let (decoded, width) = utf8_char(&raw[at..]);
            at += if decoded.is_some() { width } else { 1 };
            decoded.unwrap_or(char::REPLACEMENT_CHARACTER)
        };
        if !emit(ch.encode_utf8(&mut [0; 4]).as_bytes()) {
            return false;
        }
    }
    true
}

fn utf8_char(raw: &[u8]) -> (Option<char>, usize) {
    let width = match raw[0] {
        0..=127 => 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => 0,
    };
    let decoded = raw
        .get(..width)
        .and_then(|bytes| str::from_utf8(bytes).ok())
        .and_then(|value| value.chars().next());
    (decoded, width)
}

fn hex_quad(digits: &[u8]) -> u32 {
    digits.iter().fold(0, |code, digit| {
        code * 16 + char::from(*digit).to_digit(16).unwrap()
    })
}

// Decode mode emits a tape of structural bytes, string spans, and IEEE
// number bits. The Go adapter uses the tape to construct native Go values.
fn decode_token(kind: u8, start: usize, end: usize) -> Span {
    Span {
        start,
        end,
        escaped: usize::from(kind),
        ..Span::default()
    }
}

fn scalar_token(input: &[u8], start: usize, end: usize) -> Option<Span> {
    let kind = input[start];
    if matches!(kind, b'-' | b'0'..=b'9') {
        let value = str::from_utf8(&input[start..end])
            .ok()?
            .parse::<f64>()
            .ok()?;
        if !value.is_finite() {
            return None;
        }
        let bits = value.to_bits();
        return Some(decode_token(
            b'0',
            bits as u32 as usize,
            (bits >> 32) as usize,
        ));
    }
    Some(decode_token(kind, start, end))
}

const ITEM_NAMES: [&[u8]; 4] = [b"role", b"type", b"content", b"output"];

fn scan(scanner: &mut Scanner<'_>, mode: Mode, key: &[u8], output: &mut [Span]) -> Option<usize> {
    let mut count = 0;
    let mut emit = |span| {
        if let Some(slot) = output.get_mut(count) {
            *slot = span;
        }
        count += 1;
    };
    let mut frames: Vec<Frame> = Vec::new();
    let mut names: Vec<&[u8]> = Vec::new();
    let mut member = Span::default();
    let mut matched = Span::default();
    let mut item_fields = [Span::default(); ITEM_NAMES.len()];
    scanner.space();
    match mode {
        Mode::Top if scanner.peek() != b'{' => return None,
        Mode::Array | Mode::ArrayMembers | Mode::Items if scanner.peek() != b'[' => return None,
        _ => {}
    }
    let mut search = mode == Mode::Find;
    let mut hit = false;
    let mut start = scanner.at;
    'value: loop {
        if matches!(scanner.peek(), b'{' | b'[') {
            if frames.len() == scanner.max_depth {
                return None;
            }
            let close = if scanner.peek() == b'{' { b'}' } else { b']' };
            if mode == Mode::Decode {
                emit(decode_token(scanner.peek(), 0, 0));
            }
            scanner.at += 1;
            scanner.space();
            if !scanner.take(close) {
                frames.push(Frame {
                    start,
                    close,
                    names_base: names.len(),
                    parent_member: member,
                    matched: Span::default(),
                    search: search && !hit,
                });
                next_value(scanner, &frames, &mut names, key, &mut member, &mut hit)?;
                if mode == Mode::Decode && member.name_end != 0 {
                    emit(decode_token(b'"', member.name_start, member.name_end));
                }
                search = frames.last()?.search;
                start = scanner.at;
                continue 'value;
            }
            if mode == Mode::Decode {
                emit(decode_token(close, 0, 0));
            }
        } else {
            if !scanner.scalar() {
                return None;
            }
            if mode == Mode::Decode {
                emit(scalar_token(scanner.input, start, scanner.at)?);
            }
        }
        loop {
            let depth = frames.len();
            let span = Span {
                start,
                end: scanner.at,
                ..member
            };
            if mode == Mode::Find && hit || mode == Mode::Top && depth == 1 {
                emit(span);
            }
            if matches!(mode, Mode::Array | Mode::ArrayMembers) && depth == 1 {
                emit(Span {
                    name_start: matched.start,
                    name_end: matched.end,
                    ..span
                });
            }
            if mode == Mode::Items && depth == 1 {
                emit(span);
                for field in &mut item_fields {
                    emit(std::mem::take(field));
                }
            }
            let Some(frame) = frames.last_mut() else {
                scanner.space();
                return (scanner.at == scanner.input.len()).then_some(count);
            };
            if mode == Mode::ArrayMembers
                && depth == 2
                && frame.close == b'}'
                && matches_name(
                    &scanner.input[member.name_start + 1..member.name_end - 1],
                    member.escaped,
                    key,
                )
            {
                frame.matched = span;
            }
            if mode == Mode::Items && depth == 2 && frame.close == b'}' {
                let name = &scanner.input[member.name_start + 1..member.name_end - 1];
                for (field, key) in item_fields.iter_mut().zip(ITEM_NAMES) {
                    if matches_name(name, member.escaped, key) {
                        *field = span;
                        break;
                    }
                }
            }
            scanner.space();
            if scanner.take(b',') {
                scanner.space();
                next_value(scanner, &frames, &mut names, key, &mut member, &mut hit)?;
                if mode == Mode::Decode && member.name_end != 0 {
                    emit(decode_token(b'"', member.name_start, member.name_end));
                }
                search = frames.last()?.search;
                start = scanner.at;
                matched = Span::default();
                continue 'value;
            }
            if !scanner.take(frame.close) {
                return None;
            }
            if mode == Mode::Decode {
                emit(decode_token(frame.close, 0, 0));
            }
            let frame = frames.pop()?;
            names.truncate(frame.names_base);
            start = frame.start;
            member = frame.parent_member;
            matched = frame.matched;
            hit = mode == Mode::Find
                && frames.last().is_some_and(|parent| {
                    parent.search
                        && member.name_end != 0
                        && &scanner.input[member.name_start + 1..member.name_end - 1] == key
                });
        }
    }
}

fn fragment_flags(input: &[u8], enclosing_depth: usize) -> Option<u8> {
    let mut scanner = Scanner {
        input,
        at: 0,
        escaped_ascii: false,
        check_float: false,
        track_float: true,
        wide_number: false,
        max_depth: MAX_DEPTH - enclosing_depth,
    };
    scan(&mut scanner, Mode::Validate, &[], &mut [])?;
    Some(scanner.flags())
}

fn next_value<'a>(
    scanner: &mut Scanner<'a>,
    frames: &[Frame],
    names: &mut Vec<&'a [u8]>,
    key: &[u8],
    member: &mut Span,
    hit: &mut bool,
) -> Option<()> {
    let frame = frames.last()?;
    *member = Span::default();
    *hit = false;
    if frame.close == b'}' {
        *member = scanner.string()?;
        if frame.search {
            let raw = &scanner.input[member.name_start + 1..member.name_end - 1];
            if member.escaped != 0
                || str::from_utf8(raw).is_err()
                || names.len() - frame.names_base == 128
                || names[frame.names_base..].contains(&raw)
            {
                return None;
            }
            names.push(raw);
            *hit = raw == key;
        }
        scanner.space();
        if !scanner.take(b':') {
            return None;
        }
        scanner.space();
    }
    Some(())
}

/// # Safety
/// All nonempty buffers must point to valid memory of the specified lengths.
/// The output and flags must be writable and disjoint from the inputs.
#[unsafe(no_mangle)]
unsafe extern "C" fn jsonscan_scan(
    input: *const u8,
    len: usize,
    key: *const u8,
    key_len: usize,
    operation: u32,
    check_float: bool,
    output: *mut Span,
    capacity: usize,
    flags: *mut u8,
) -> isize {
    ffi_boundary(|| {
        let input = if len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(input, len) }
        };
        let key = if key_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(key, key_len) }
        };
        let output = unsafe { slice::from_raw_parts_mut(output, capacity) };
        let mode = match operation {
            0 => Mode::Top,
            1 => Mode::Array,
            2 => Mode::ArrayMembers,
            3 => Mode::Find,
            4 => Mode::Validate,
            5 => Mode::Decode,
            6 => Mode::Items,
            _ => return -1,
        };
        let mut scanner = Scanner {
            input,
            at: 0,
            escaped_ascii: false,
            check_float,
            track_float: mode == Mode::Top,
            wide_number: false,
            max_depth: MAX_DEPTH,
        };
        match scan(&mut scanner, mode, key, output) {
            Some(count) => {
                unsafe {
                    *flags = u8::from(scanner.escaped_ascii) | (u8::from(scanner.wide_number) << 1)
                };
                count as isize
            }
            None => -1,
        }
    })
}

mod mutations;
