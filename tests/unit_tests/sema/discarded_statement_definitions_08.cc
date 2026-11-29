// RUN: %cxx -verify -fsyntax-only %s

template <class T> struct D {
  ~D() { T::nope; } // expected-error {{type 'int' cannot be used prior to '::' because it has no members}}
};

struct H {
  D<int> m;
};

int main() {
  if constexpr (false) {
    H h;
  }
  return 0;
}
