// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

char a[] = ("abc");
constexpr char b[] = ("ab");
static_assert(sizeof(a) == 4);
static_assert(b[1] == 'b');

struct S {
  char m[4];
};

constexpr S s{("xy")};
static_assert(s.m[1] == 'y');

constexpr char c[] = {("cd")};
static_assert(c[1] == 'd');

char d[4] = (("ef"));
