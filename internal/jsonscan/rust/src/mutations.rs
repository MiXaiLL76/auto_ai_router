use std::{collections::HashMap, slice};

#[repr(C)]
pub struct RewriteField {
    name_start: usize,
    name_end: usize,
    value_start: usize,
    value_end: usize,
    present: usize,
}

#[repr(C)]
pub struct RewrittenField {
    field: usize,
    start: usize,
    end: usize,
}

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

fn quote(out: &mut Output<'_>, name: &[u8]) {
    quote_string(out, name, false);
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
}

fn escaped_ascii(input: &[u8]) -> bool {
    memchr::memchr_iter(b'\\', input).any(|at| {
        input
            .get(at + 1..at + 5)
            .is_some_and(|tail| tail.starts_with(b"u00") && matches!(tail[3], b'2'..=b'7'))
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn jsonscan_escaped_ascii(input: Bytes) -> bool {
    escaped_ascii(unsafe { input.get() })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn jsonscan_rewrite(
    body: Bytes,
    packed: Bytes,
    fields: *const RewriteField,
    source_count: usize,
    field_count: usize,
    output: *mut u8,
    output_len: usize,
    layout: *mut RewrittenField,
    layout_len: *mut usize,
    escaped: *mut bool,
) -> usize {
    let body = unsafe { body.get() };
    let packed = unsafe { packed.get() };
    let fields = if field_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(fields, field_count) }
    };
    let mut out = Output {
        bytes: unsafe { slice::from_raw_parts_mut(output, output_len) },
        at: 0,
    };
    let name = |field: &RewriteField| &packed[field.name_start..field.name_end];
    let mut source_last = HashMap::with_capacity(source_count);
    let mut edits = HashMap::with_capacity(field_count - source_count);
    for (index, field) in fields.iter().enumerate() {
        if index < source_count {
            source_last.insert(name(field), index);
        } else {
            edits.insert(name(field), index);
        }
    }

    let mut count = 0;
    out.write(b"{");
    let mut write_field = |index: usize, value: &RewriteField, data: &[u8]| {
        if count > 0 {
            out.write(b",");
        }
        quote(&mut out, name(&fields[index]));
        out.write(b":");
        let start = out.at;
        out.write(&data[value.value_start..value.value_end]);
        unsafe {
            layout.add(count).write(RewrittenField {
                field: index,
                start,
                end: out.at,
            })
        };
        count += 1;
    };
    for (index, field) in fields.iter().take(source_count).enumerate() {
        if source_last[name(field)] != index {
            continue;
        }
        match edits.remove(name(field)) {
            Some(edit) if fields[edit].present != 0 => write_field(index, &fields[edit], packed),
            Some(_) => {}
            None => write_field(index, field, body),
        }
    }
    for (index, field) in fields.iter().enumerate().skip(source_count) {
        if field.present == 0 {
            continue;
        }
        if let Some(edit) = edits.remove(name(field))
            && fields[edit].present != 0
        {
            write_field(index, &fields[edit], packed);
        }
    }
    out.write(b"}");
    unsafe {
        *layout_len = count;
        *escaped |= fields[source_count..]
            .iter()
            .any(|field| escaped_ascii(&packed[field.value_start..field.value_end]));
    }
    out.at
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
    checked: bool,
) -> i32 {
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
        if checked {
            let Some(element_flags) = super::fragment_flags(element, 2) else {
                return -1;
            };
            flags |= element_flags;
        }
        out.write(element);
        at += length;
    }
    out.write(b"]");
    out.write(&body[end..]);
    i32::from(flags)
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct EditorMember {
    name_start: usize,
    prev_end: usize,
    value_start: usize,
    end: usize,
    patch_from: usize,
    patch_to: usize,
    edit: usize,
    replacement: usize,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Patch {
    start: usize,
    end: usize,
    replacement: usize,
}

const ROOT_PARENT: usize = usize::MAX;
const REMOVE: usize = usize::MAX;

struct EditorFrame {
    close: u8,
    enabled: bool,
    parent: usize,
    members_base: usize,
    owner: EditorMember,
    prev_end: usize,
}

type Opaque = extern "C" fn(usize, usize, usize, usize) -> i32;
type Visit = extern "C" fn(usize, usize, *mut EditorMember, usize, usize) -> i32;
type Finish = extern "C" fn(usize, *const Patch, usize);

// A Go callback can access the input bytes. Keep only the raw pointer
// between scanner steps, so no Rust shared borrow spans a callback.
struct EditorCursor {
    body: Bytes,
    at: usize,
}

impl EditorCursor {
    fn scan<T>(&mut self, read: impl FnOnce(&mut super::Scanner<'_>) -> T) -> T {
        let mut scanner = super::Scanner {
            input: unsafe { self.body.get() },
            at: self.at,
            escaped_ascii: false,
            check_float: false,
            track_float: false,
            wide_number: false,
            max_depth: super::MAX_DEPTH,
        };
        let result = read(&mut scanner);
        self.at = scanner.at;
        result
    }
}

struct Editor {
    cursor: EditorCursor,
    handle: usize,
    opaque: Opaque,
    visit: Visit,
    members: Vec<EditorMember>,
    patches: Vec<Patch>,
}

impl Editor {
    fn next(&mut self, frame: &EditorFrame) -> Option<(EditorMember, bool, usize)> {
        if frame.close == b']' {
            return Some((EditorMember::default(), frame.enabled, frame.parent));
        }
        let name = self.cursor.scan(|scanner| {
            let name = scanner.string()?;
            scanner.space();
            if !scanner.take(b':') {
                return None;
            }
            scanner.space();
            Some(name)
        })?;

        let mut opaque = false;
        if frame.enabled {
            match (self.opaque)(self.handle, name.name_start, name.name_end, name.escaped) {
                0 => {}
                1 => opaque = true,
                _ => return None,
            }
        }
        let member = EditorMember {
            name_start: name.name_start,
            prev_end: frame.prev_end,
            value_start: self.cursor.at,
            patch_from: self.patches.len(),
            ..EditorMember::default()
        };
        Some((member, frame.enabled && !opaque, name.name_start))
    }

    fn walk(&mut self) -> Option<()> {
        self.cursor.scan(|scanner| scanner.space());
        let mut stack: Vec<EditorFrame> = Vec::new();
        let mut owner = EditorMember::default();
        let mut parent = ROOT_PARENT;
        let mut enabled = true;

        'value: loop {
            let close = match self.cursor.scan(|scanner| scanner.peek()) {
                b'{' => Some(b'}'),
                b'[' => Some(b']'),
                _ => None,
            };
            if let Some(close) = close {
                if stack.len() == super::MAX_DEPTH {
                    return None;
                }
                self.cursor.at += 1;
                let prev_end = self.cursor.at;
                self.cursor.scan(|scanner| scanner.space());
                if !self.cursor.scan(|scanner| scanner.take(close)) {
                    let frame = EditorFrame {
                        close,
                        enabled,
                        parent,
                        members_base: self.members.len(),
                        owner,
                        prev_end,
                    };
                    (owner, enabled, parent) = self.next(&frame)?;
                    stack.push(frame);
                    continue 'value;
                }
            } else if !self.cursor.scan(|scanner| scanner.scalar()) {
                return None;
            }

            loop {
                let Some(frame) = stack.last_mut() else {
                    self.cursor.scan(|scanner| scanner.space());
                    return (self.cursor.at == self.cursor.body.len).then_some(());
                };
                if frame.enabled && frame.close == b'}' {
                    owner.end = self.cursor.at;
                    owner.patch_to = self.patches.len();
                    frame.prev_end = owner.end;
                    self.members.push(owner);
                }
                self.cursor.scan(|scanner| scanner.space());
                if self.cursor.scan(|scanner| scanner.take(b',')) {
                    self.cursor.scan(|scanner| scanner.space());
                    (owner, enabled, parent) = self.next(frame)?;
                    continue 'value;
                }
                if !self.cursor.scan(|scanner| scanner.take(frame.close)) {
                    return None;
                }
                let frame = stack.pop()?;
                if frame.enabled && frame.close == b'}' {
                    let members = &mut self.members[frame.members_base..];
                    if (self.visit)(
                        self.handle,
                        frame.parent,
                        members.as_mut_ptr(),
                        members.len(),
                        self.patches.len(),
                    ) != 0
                    {
                        return None;
                    }
                    record(members, &mut self.patches);
                    self.members.truncate(frame.members_base);
                }
                owner = frame.owner;
            }
        }
    }
}

fn discard(member: &EditorMember, patches: &mut [Patch]) {
    patches[member.patch_from..member.patch_to].fill(Patch::default());
}

fn record(members: &[EditorMember], patches: &mut Vec<Patch>) {
    let mut at = 0;
    while let Some(member) = members.get(at) {
        at += 1;
        if member.edit == 0 {
            continue;
        }
        discard(member, patches);
        if member.edit == 1 {
            patches.push(Patch {
                start: member.value_start,
                end: member.end,
                replacement: member.replacement,
            });
            continue;
        }
        let mut end = member.end;
        while let Some(removed) = members.get(at).filter(|next| next.edit == 2) {
            discard(removed, patches);
            end = removed.end;
            at += 1;
        }
        let (start, end) = match members.get(at) {
            Some(next) => (member.name_start, next.name_start),
            None => (member.prev_end, end),
        };
        patches.push(Patch {
            start,
            end,
            replacement: REMOVE,
        });
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn jsonscan_edit_objects(
    body: Bytes,
    handle: usize,
    opaque: Opaque,
    visit: Visit,
    finish: Finish,
) -> bool {
    let mut editor = Editor {
        cursor: EditorCursor { body, at: 0 },
        handle,
        opaque,
        visit,
        members: Vec::new(),
        patches: Vec::new(),
    };
    if editor.walk().is_none() {
        return false;
    }
    editor.patches.retain(|patch| patch.end != 0);
    editor.patches.sort_unstable_by_key(|patch| patch.start);
    if !editor.patches.is_empty() {
        finish(handle, editor.patches.as_ptr(), editor.patches.len());
    }
    true
}

#[unsafe(no_mangle)]
unsafe extern "C" fn jsonscan_apply_patches(
    body: Bytes,
    patches: *const Patch,
    count: usize,
    replacements: *const Bytes,
    replacement_count: usize,
    output: *mut u8,
    output_len: usize,
) {
    let body = unsafe { body.get() };
    let patches = unsafe { slice::from_raw_parts(patches, count) };
    let replacements = if replacement_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(replacements, replacement_count) }
    };
    let mut out = Output {
        bytes: unsafe { slice::from_raw_parts_mut(output, output_len) },
        at: 0,
    };
    let mut at = 0;
    for patch in patches {
        out.write(&body[at..patch.start]);
        if patch.replacement != REMOVE {
            out.write(unsafe { replacements[patch.replacement].get() });
        }
        at = patch.end;
    }
    out.write(&body[at..]);
}

#[unsafe(no_mangle)]
unsafe extern "C" fn jsonscan_replace(
    body: Bytes,
    start: usize,
    end: usize,
    replacement: Bytes,
    output: *mut u8,
    capacity: usize,
) -> i32 {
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
    i32::from(flags)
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
) -> usize {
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
    size
}

mod typed {
    use super::{Bytes, Output, quote_string};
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
    ) -> bool {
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
            return false;
        };
        let Some(spans) = spans.get(..count) else {
            return false;
        };
        let mut seen: u32 = 0;
        for span in spans {
            let name = &body[span.name_start + 1..span.name_end - 1];
            // Let Go handle escaped names and Unicode simple case folding.
            if span.escaped != 0 || !name.is_ascii() {
                return false;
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
                return false;
            }
            seen |= bit;
            let raw = &body[span.start..span.end];
            let kind = fields[index].kind;
            if kind != RAW && raw == b"null" {
                continue;
            }
            let Some(bits) = scalar(kind, raw) else {
                return false;
            };
            values[index] = Value {
                start: span.start,
                end: span.end,
                bits,
            };
        }
        true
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
    ) -> usize {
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
        out.at
    }
}
