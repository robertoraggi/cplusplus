// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T> struct D {
  ~D() { T::nope; }
};

D<int> make();

int main() {
  if constexpr (false) {
    make();
  }
  return 0;
}
