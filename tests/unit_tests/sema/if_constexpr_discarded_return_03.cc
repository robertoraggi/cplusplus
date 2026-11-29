// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

int main() {
  if constexpr (false) {
    struct L {
      auto g() { return 1; }
    };
    static_assert(__is_same(decltype(L{}.g()), int));
  }
  return 0;
}
