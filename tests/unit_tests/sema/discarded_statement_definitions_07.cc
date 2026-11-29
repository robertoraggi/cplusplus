// RUN: %cxx -verify -fsyntax-only %s

template <class T> int bad() { return T::nope; } // expected-error {{type 'int' cannot be used prior to '::' because it has no members}}

struct H {
  int x = bad<int>(); // expected-note {{in instantiation of function template specialization 'bad<int>' requested here}}
};

int main() {
  if constexpr (false) {
    H h;
  }
  return 0;
}
