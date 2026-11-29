// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct M {
  M() = default;
  M(const M&) = delete;
  M(M&&) = default;
};

void local() {
  M m;
  throw m;
}

void parameter(M m) { throw m; }

void rvalueReference(M&& r) { throw r; }

void parenthesized() {
  M m;
  throw (m);
}

void declaredInsideTryBlock() {
  try {
    M m;
    throw m;
  } catch (...) {
  }
}

void nestedBlockInsideTryBlock() {
  try {
    M m;
    {
      throw m;
    }
  } catch (...) {
  }
}

void declaredInsideFunctionTryBlock() try {
  M m;
  throw m;
} catch (...) {
}

void handlerOfFunctionTryBlock(M m) try {
} catch (...) {
  throw m;
}

void handler() {
  M m;
  try {
  } catch (...) {
    throw m;
  }
}

void lambdaLocal() {
  try {
    [] {
      M m;
      throw m;
    }();
  } catch (...) {
  }
}

template <class T>
void templateLocal() {
  T t;
  throw t;
}

template void templateLocal<M>();

struct S {
  void deferredLocal() {
    M m;
    throw m;
  }
};
