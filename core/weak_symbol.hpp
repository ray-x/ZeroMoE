#pragma once
// Optional hooks supplied by the patched ggml: a missing weak function resolves to null on ELF and Mach-O. COFF linkers reject
// the same weak reference made from several objects, so the Windows build references the hooks strongly; it always applies the
// full patch series and links ggml statically, so they exist.
#if defined(_WIN32)
#define ZM_WEAK
#else
#define ZM_WEAK __attribute__((weak))
#endif
