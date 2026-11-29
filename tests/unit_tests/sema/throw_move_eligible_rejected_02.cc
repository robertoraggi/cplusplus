// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct M {
  M() = default;
  M(const M&) = delete;
  M(M&&) = default;
};

void lambdaScope() {
  M m;
  [&] { throw m; }(); // expected-error {{use of deleted function 'M'}}
}

template <class T>
void tryBlock() {
  T t;
  try {
    throw t; // expected-error {{use of deleted function 'M'}}
  } catch (...) {
  }
}

template void tryBlock<M>(); // expected-note {{in instantiation of function template specialization 'tryBlock<M>' requested here}}
