// RUN: %cxx -verify -fsyntax-only %s

// [expr.prim.lambda.capture]/5 - a simple-capture shall denote a local entity.

struct NonTrivial {
  NonTrivial() {}
  NonTrivial(const NonTrivial&) {}
  int v = 0;
};

int glob = 1;
static int stat_ = 2;
typedef int MyInt;
int fnx(int);

struct WithMember {
  int m;
  void f() {
    // expected-error@+1 {{class member 'm' cannot appear in capture list as it is not a variable}}
    auto bad = [m] { return 0; };
  }
};

int main() {
  static int loc = 3;

  // expected-error@+2 {{use of undeclared identifier 'z'}}
  // expected-error@+1 {{use of undeclared identifier 'z'}}
  auto bad1 = [z] { return z; };

  NonTrivial nt;
  auto ok = [nt] { return nt.v; };

  // expected-error@+1 {{'this' cannot be captured in this context}}
  auto bad3 = [*this] { return 0; };

  // expected-error@+1 {{'glob' cannot be captured because it does not have automatic storage duration}}
  auto bad4 = [glob] { return glob; };

  // expected-error@+1 {{'stat_' cannot be captured because it does not have automatic storage duration}}
  auto bad5 = [stat_] { return stat_; };

  // expected-error@+1 {{'loc' cannot be captured because it does not have automatic storage duration}}
  auto bad6 = [loc] { return loc; };

  // expected-error@+1 {{'MyInt' in capture list does not name a variable}}
  auto bad7 = [MyInt] { return 0; };

  // expected-error@+1 {{'fnx' in capture list does not name a variable}}
  auto bad8 = [fnx] { return fnx(1); };

  // expected-error@+1 {{'this' cannot be captured in this context}}
  auto bad9 = [this] { return 0; };

  return 0;
}
