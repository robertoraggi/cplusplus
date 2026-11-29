// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

static_assert(0x1.p0 == 1.0);
static_assert(0x1.p-1f == 0.5f);
static_assert(0xA.P1L == 20.0L);
static_assert(0x1'0.p0 == 16.0);
static_assert(0x.8p1 == 1.0);
