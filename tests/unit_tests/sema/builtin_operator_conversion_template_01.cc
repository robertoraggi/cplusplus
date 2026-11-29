// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

template <bool B, class T = int>
struct enable_if {};

template <class T>
struct enable_if<true, T> {
  using type = T;
};

struct Float {
  template <typename enable_if<true>::type = 0>
  operator float() const;
};

struct FloatReference {
  template <int = 0>
  operator float&();
};

bool compare(Float f) { return f == 0; }

float add(Float f) { return f + 1; }

bool less(Float f) { return f < 1.0; }

float choose(bool c, Float f) { return c ? f : 1.0f; }

void accumulate(float& total, Float f) { total += f; }

void increment(FloatReference f) { f += 1; }
