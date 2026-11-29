// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

void g() {
  auto f = [](auto s) -> void { s.x = 0; };
  if constexpr (false) {
    f(0);
  }
}
