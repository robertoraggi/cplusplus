// RUN: %cxx -verify -fcheck %s

struct NoOp {};

void test(NoOp n) {
  n += {1, 2};  // expected-error {{invalid use of braced-init-list in compound assignment}}
}
