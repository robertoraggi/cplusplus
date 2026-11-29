// RUN: %cxx -verify -fsyntax-only %s

template <class T> constexpr int cf() { return T::nope; } // expected-error {{type 'int' cannot be used prior to '::' because it has no members}}

int main() {
  if constexpr (false) {
    static_assert(cf<int>() == 1); // expected-error {{static assertion expression is not an integral constant expression}}
  }
  return 0;
}
