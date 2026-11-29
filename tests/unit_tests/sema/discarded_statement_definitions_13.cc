// RUN: %cxx -verify -fsyntax-only %s

void g() {
  auto f = [](auto s) { s.x = 0; }; // expected-error {{invalid member access into expression of type 'int'}}
  if constexpr (false) {
    f(0);
  }
}
