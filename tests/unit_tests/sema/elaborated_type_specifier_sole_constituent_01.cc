// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

struct A {
  int x = 0;
};

auto make() -> A* { return new struct A; }

auto alias() -> int {
  using X = struct A;
  X value;
  value.x = 1;
  return value.x + static_cast<int>(sizeof(struct A));
}

namespace N {
struct Outer {
  using Y = struct Fresh;
};
}  // namespace N

auto fresh(N::Outer::Y* p) -> N::Fresh* { return p; }

template <typename T>
struct W {
  using Z = struct A;
  Z z;
};

auto member() -> int {
  W<int> w;
  return w.z.x;
}
