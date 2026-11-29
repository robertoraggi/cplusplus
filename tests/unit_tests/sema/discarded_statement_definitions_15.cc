// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T> int bad() { return T::nope; }

int main() {
  if constexpr (false) {
    struct L {
      int m = bad<int>();
      static int h(int = bad<int>());
    };
  }
  return 0;
}
