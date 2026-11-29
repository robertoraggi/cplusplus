// RUN: %cxx -verify -fsyntax-only %s

template <class T> int bound() {
  T local[](("ef")); // expected-error {{cannot initialize an array of 'char16_t' with a string literal of element type 'char'}}
  return sizeof(local);
}

int x = bound<char16_t>(); // expected-note {{in instantiation of function template specialization 'bound<char16_t>' requested here}}
