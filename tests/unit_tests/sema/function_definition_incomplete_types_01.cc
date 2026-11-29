// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

struct Incomplete;

void parameter(Incomplete) {}  // expected-error {{parameter type 'Incomplete' of a function definition is incomplete}}
Incomplete result() { throw 1; }  // expected-error {{return type 'Incomplete' of a function definition is incomplete}}

void declaration(Incomplete);
Incomplete declared();
void deleted(Incomplete) = delete;

template <class T>
struct Checked {
  static_assert(sizeof(T) == 0, "instantiated");  // expected-error {{"instantiated"}}
};

void instantiates(Checked<int>) {}  // expected-note {{in instantiation of template class 'Checked<int>' requested here}}

struct Self {
  Self copy(Self other) { return other; }
};

template <class T>
void dependent(T, Checked<T>) {}
