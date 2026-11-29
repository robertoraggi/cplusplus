// RUN: %cxx -verify -fsyntax-only %s

template <class T> int bad() { return T::nope; } // expected-error {{type 'int' cannot be used prior to '::' because it has no members}}

int main() {
  if constexpr (false) {
    struct L {
      static void g() { (void)bad<int>(); } // expected-note {{in instantiation of function template specialization 'bad<int>' requested here}}
    };
  }
  return 0;
}
