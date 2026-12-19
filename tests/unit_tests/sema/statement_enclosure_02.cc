// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

void f(int n) {
  // expected-error@+1 {{'case' label outside a switch statement}}
  case 0:;
  // expected-error@+1 {{'default' label outside a switch statement}}
  default:;
  switch (n) {
    case 1: {
      struct L {
        void g(int m) {
          // expected-error@+1 {{'case' label outside a switch statement}}
          case 2:;
        }
      };
    }
    default:
      break;
  }
}
