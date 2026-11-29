// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

#include <meta>

struct M {
  M() = default;
  M(const M&) = delete;
  M(M&&) = default;
};

M direct() {
  M m;
  return [:^^m:];
}

M parenthesized() {
  M m;
  return ([:^^m:]);
}

void thrown() {
  M m;
  throw [:^^m:];
}
