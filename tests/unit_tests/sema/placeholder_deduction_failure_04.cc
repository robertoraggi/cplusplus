// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

int use() {
  auto lambda = [captured = undeclared] { return captured; };
  // expected-error@-1 {{use of undeclared identifier 'undeclared'}}
  return lambda();
}
