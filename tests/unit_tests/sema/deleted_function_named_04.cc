// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

void deleted() = delete;

void call() {
  deleted();
  // expected-error@-1 {{use of deleted function 'deleted'}}
  (deleted)();
  // expected-error@-1 {{use of deleted function 'deleted'}}
}

struct S {
  static void shared() = delete;
};

template <class T>
void instantiated() {
  auto p = &T::shared;
  // expected-error@-1 {{use of deleted function 'shared'}}
}

template void instantiated<S>();
// expected-note@-1 {{in instantiation of function template specialization 'instantiated<S>' requested here}}
