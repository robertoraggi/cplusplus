// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

void f(int n) {
  // expected-error@+1 {{'break' outside an iteration or switch statement}}
  break;
  // expected-error@+1 {{'continue' outside an iteration statement}}
  continue;
  switch (n) {
    case 0:
      break;
    default:
      // expected-error@+1 {{'continue' outside an iteration statement}}
      continue;
  }
  for (;;) {
    switch (n) {
      case 1:
        continue;
    }
    break;
  }
  while (n) {
    auto g = [] {
      // expected-error@+1 {{'break' outside an iteration or switch statement}}
      break;
    };
  }
}
