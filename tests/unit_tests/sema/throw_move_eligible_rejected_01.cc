// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct M {
  M() = default;
  M(const M&) = delete;
  M(M&&) = default;
};

void tryBlock() {
  M m;
  try {
    throw m; // expected-error {{use of deleted function 'M'}}
  } catch (...) {
  }
}

void blockInsideTryBlock() {
  M m;
  try {
    {
      throw m; // expected-error {{use of deleted function 'M'}}
    }
  } catch (...) {
  }
}

void functionTryBlock(M m) try {
  throw m; // expected-error {{use of deleted function 'M'}}
} catch (...) {
}

void tryBlockInLoop() {
  for (M m;;) {
    try {
      throw m; // expected-error {{use of deleted function 'M'}}
    } catch (...) {
    }
  }
}

void rvalueReference(M&& r) {
  try {
    throw r; // expected-error {{use of deleted function 'M'}}
  } catch (...) {
  }
}

struct C {
  M m;
  C(M p) try : m(static_cast<M&&>(p)) {
    throw p; // expected-error {{use of deleted function 'M'}}
  } catch (...) {
  }

  void deferred() {
    M m;
    try {
      throw m; // expected-error {{use of deleted function 'M'}}
    } catch (...) {
    }
  }
};
