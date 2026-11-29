// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

constexpr char a[2][3] = {"ab"};
static_assert(a[0][1] == 'b' && a[0][2] == 0 && a[1][0] == 0);

constexpr char b[2][3] = {"ab", ("cd")};
static_assert(b[0][0] == 'a' && b[1][1] == 'd');

constexpr char c[2][3] = {{"ab"}, {("cd")}};
static_assert(c[1][0] == 'c');

struct S {
  char m[3];
  int k;
};

constexpr S s[2] = {"ab", 1, ("cd"), 2};
static_assert(s[0].m[1] == 'b' && s[1].m[0] == 'c' && s[1].k == 2);
