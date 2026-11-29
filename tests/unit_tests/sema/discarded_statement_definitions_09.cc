// RUN: %cxx -verify -fsyntax-only %s

template <class T> struct C {
  C() = default;
  int x = T::nope; // expected-error {{type 'int' cannot be used prior to '::' because it has no members}}
};

int main() {
  if constexpr (false) {
    C<int> c;
  }
  return 0;
}
