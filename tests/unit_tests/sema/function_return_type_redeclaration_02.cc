// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

int f1();        // expected-note {{previous declaration is here}}
const int f1();  // expected-error {{conflicting declaration of 'f1'}}
int c1 = f1();

auto f2();
auto f2() { return 1; }
auto f2();
int c2 = f2();

int f3();   // expected-note {{previous declaration is here}}
auto f3();  // expected-error {{conflicting declaration of 'f3'}}

auto f4() -> int;
int f4();

auto f5();            // expected-note {{previous declaration is here}}
decltype(auto) f5();  // expected-error {{conflicting declaration of 'f5'}}

struct S {
  int g();   // expected-note {{previous declaration is here}}
  long g();  // expected-error {{conflicting declaration of 'g'}}
  auto h();
};

auto S::h() { return 2; }
int c3 = S().h();

extern "C" int f6();  // expected-note {{previous declaration is here}}

namespace N {
extern "C" long f6();  // expected-error {{conflicting declaration of 'f6'}}
}

template <class T>
int f7(T);
template <class T>
long f7(T);

void f8(const int);
void f8(int) {}
