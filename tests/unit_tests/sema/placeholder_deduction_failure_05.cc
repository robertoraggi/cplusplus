// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

int sum() {
  int total = 0;
  for (auto element : undeclared) total += element;
  // expected-error@-1 {{use of undeclared identifier 'undeclared'}}
  return total;
}
