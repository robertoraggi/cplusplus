// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

void f(int);
void f(double);

void single(int);

using P = void (*)(int);

template <P>
struct Constant {};

Constant<f> constant;
Constant<&f> address;

struct Aggregate {
  P p;
};

struct Converting {
  Converting(P);
};

struct Operand {};
void operator+(Operand, P);

void take(P);

P returned() { return f; }

void targets(bool c, Operand o) {
  P initialized = f;
  P braced{&f};
  P array[] = {f, &f};
  Aggregate aggregate = {f};
  Converting converting = f;
  void (&reference)(int) = (f);
  P assigned;
  assigned = f;
  assigned = &f;
  (P) f;
  static_cast<P>(&f);
  auto functional = P(f);
  auto functionalList = P{f};
  o + f;
  take(f);
  take(&f);
}

void singleFunction() {
  single;
  (void)single;
  auto size = sizeof(&single);
  single, 1;
}
