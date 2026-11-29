// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T> struct D {
  ~D() { T::nope; }
};

int main() {
  if constexpr (false) {
    D<int> d;
  }
  return 0;
}
