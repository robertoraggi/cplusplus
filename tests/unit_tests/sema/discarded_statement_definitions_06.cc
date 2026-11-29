// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T> int bad() { return T::nope; }

auto f() {
  if constexpr (false) {
    return bad<int>();
  }
  return 0;
}

int main() { return f(); }
