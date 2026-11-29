// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct B {
  // expected-error@+1 {{requested alignment is not a power of 2}}
  [[gnu::aligned(3)]] int m;
  [[gnu::aligned(16)]] int aligned;
};
static_assert(alignof(B) == 16);

// expected-error@+1 {{requested alignment is not a power of 2}}
[[gnu::aligned(3)]] int g;
[[gnu::aligned(32)]] int h;
static_assert(alignof(h) == 32);

void f() {
  [[gnu::aligned(64)]] int local;
  static_assert(alignof(local) == 64);
}
