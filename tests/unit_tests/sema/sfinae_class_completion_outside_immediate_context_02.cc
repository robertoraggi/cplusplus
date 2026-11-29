// RUN: %cxx -verify -fsyntax-only %s
// [temp.deduct.general]/8

template <typename T>
struct Bad {
  static_assert(sizeof(T) == 0);  // expected-error {{static assert failed}}
  using type = int;
};

template <typename T>
auto probe(int) -> typename Bad<T>::type;  // expected-note {{in instantiation of template class 'Bad<int>' requested here}}

template <typename T>
auto probe(...) -> int;

int value = probe<int>(0);
