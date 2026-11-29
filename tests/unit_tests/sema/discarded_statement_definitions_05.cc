// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T> int bad() { return T::nope; }

int main() {
  if constexpr (true) {
  } else {
    if constexpr (true) {
      return bad<int>();
    }
  }
  return 0;
}
