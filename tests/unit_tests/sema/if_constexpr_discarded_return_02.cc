// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

int main() {
  if constexpr (false) {
    auto l = [] { return 1; };
    static_assert(__is_same(decltype(l()), int));
  }
  return 0;
}
