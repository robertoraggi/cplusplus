// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T> struct S {
  static int v;
};

template <class T> int S<T>::v = T::nope;

int main() {
  if constexpr (false) {
    return S<int>::v;
  }
  return 0;
}
