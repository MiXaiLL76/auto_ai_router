#ifndef JSONSCAN_RUST_EDITOR_H
#define JSONSCAN_RUST_EDITOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct { const uint8_t *data; size_t len; } jsonscan_bytes;
typedef struct {
    size_t name_start, prev_end, value_start, end, patch_from, patch_to, edit, replacement;
} editor_member;
typedef struct { size_t start, end, replacement; } editor_patch;

typedef int (*editor_opaque)(uintptr_t, size_t, size_t, size_t);
typedef int (*editor_visit)(uintptr_t, size_t, editor_member *, size_t, size_t);
typedef void (*editor_finish)(uintptr_t, editor_patch *, size_t);

bool jsonscan_edit_objects(jsonscan_bytes, uintptr_t, editor_opaque, editor_visit, editor_finish);
/* NULL output measures the result. Returns -1 on invalid patches or capacity. */
ptrdiff_t jsonscan_apply_patches(jsonscan_bytes, const editor_patch *, size_t,
	const jsonscan_bytes *, size_t, uint8_t *, size_t);

#endif
