// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct Pair {
  int a;
  int b;
  static constexpr int k = 9;
};

struct Nested {
  Pair p;
  int c;
};

constexpr int v = 11;
constexpr int w = 22;

constexpr int a[] = {[:^^v:]};
static_assert(sizeof(a) == sizeof(int) && a[0] == 11);

constexpr int b[] = {[:^^v:], [:^^w:] + 1};
static_assert(sizeof(b) == 2 * sizeof(int) && b[0] == 11 && b[1] == 23);

constexpr Pair p1 = {[:^^v:], [:^^w:]};
static_assert(p1.a == 11 && p1.b == 22);

constexpr Pair p2 = {.a = [:^^v:], .b = [:^^w:]};
static_assert(p2.a == 11 && p2.b == 22);

constexpr Nested n = {{[:^^v:], [:^^w:]}, [:^^Pair::k:]};
static_assert(n.p.a == 11 && n.p.b == 22 && n.c == 9);

constexpr int x{[:^^v:]};
static_assert(x == 11);

template <auto R>
constexpr int fromSplice() {
  int arr[] = {[:R:], [:R:] + 1};
  Pair s = {[:R:], arr[1]};
  return s.a + s.b;
}

static_assert(fromSplice<^^v>() == 23);

consteval int heapSplice() {
  int* q = new int[]{[:^^v:], [:^^w:]};
  int sum = q[0] + q[1];
  delete[] q;
  return sum;
}

static_assert(heapSplice() == 33);
