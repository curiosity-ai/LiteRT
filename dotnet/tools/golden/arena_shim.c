// malloc-logging LD_PRELOAD shim used by arena_sizes.py to read the sizes of upstream's arena buffers.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static int on() { static int v = -1; if (v < 0) { const char* e = getenv("ARENA_LOG_MIN"); v = e ? atoi(e) : 0; } return v; }
static void logsz(const char* k, size_t n) {
  int m = on(); if (m <= 0 || n < (size_t)m) return;
  char b[64]; int l = snprintf(b, sizeof b, "@@%s %zu\n", k, n); if (write(2, b, l) < 0) {}
}
void* malloc(size_t n) { static void* (*r)(size_t); if (!r) r = dlsym(RTLD_NEXT, "malloc"); void* p = r(n); logsz("malloc", n); return p; }
void* realloc(void* q, size_t n) { static void* (*r)(void*, size_t); if (!r) r = dlsym(RTLD_NEXT, "realloc"); void* p = r(q, n); logsz("realloc", n); return p; }
int posix_memalign(void** p, size_t a, size_t n) { static int (*r)(void**, size_t, size_t); if (!r) r = dlsym(RTLD_NEXT, "posix_memalign"); int v = r(p, a, n); logsz("memalign", n); return v; }
void* aligned_alloc(size_t a, size_t n) { static void* (*r)(size_t, size_t); if (!r) r = dlsym(RTLD_NEXT, "aligned_alloc"); void* p = r(a, n); logsz("aligned", n); return p; }
