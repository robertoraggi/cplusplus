// RUN: %cxx -verify -fsyntax-only %s

void checked_branches() {
  if (false) {
    static_assert(false);  // expected-error {{static assert failed}}
  }
  while (false) {
    static_assert(false);  // expected-error {{static assert failed}}
  }
  for (; false;) {
    static_assert(false);  // expected-error {{static assert failed}}
  }
  switch (1) {
    case 0:
      static_assert(false);  // expected-error {{static assert failed}}
      break;
    default:
      break;
  }
}

template <class T>
void checked_template() {
  if (false) {
    static_assert(sizeof(T) == 0);  // expected-error {{static assert failed}}
  }
}

template <class T>
void discarded_template() {
  if constexpr (false) {
    static_assert(sizeof(T) == 0);
  }
}

void instantiate() {
  checked_template<int>();  // expected-note {{in instantiation of function template specialization 'checked_template<int>' requested here}}
  discarded_template<int>();
}
