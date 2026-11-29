// RUN: %cxx -verify -fsyntax-only %s

struct A {
  char m[3];
};

struct P {
  const wchar_t* p;
};

struct W {
  wchar_t m[3];
};

constexpr int g(A) { return 1; }
constexpr int g(P) { return 2; }
constexpr int h(W) { return 1; }
constexpr int h(A) { return 2; }

static_assert(g({"ab"}) == 1);
static_assert(g({("ab")}) == 1);
static_assert(g({L"ab"}) == 2);
static_assert(g({(L"ab")}) == 2);
static_assert(h({L"ab"}) == 1);
static_assert(h({"ab"}) == 2);
static_assert(h({("ab")}) == 2);
static_assert(h({(L"ab")}) == 1);

struct L {
  char m[2];
};

struct Q {
  const char* p;
};

constexpr int t(L) { return 1; } // expected-note {{candidate function}}
constexpr int t(Q) { return 2; } // expected-note {{candidate function}}

static_assert(t({("a")}) == 1); // expected-error {{call to function is ambiguous}}
