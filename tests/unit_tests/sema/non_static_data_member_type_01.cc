// RUN: %cxx -verify -fsyntax-only %s

struct Y;

struct Abstract {
  virtual void f() = 0;
};

struct Complete {};

struct Members {
  // expected-error@+1 {{non-static data member has incomplete type 'Y'}}
  Y y;
  // expected-error@+1 {{non-static data member has incomplete type 'Y [2][3]'}}
  Y ys[2][3];
  // expected-error@+1 {{non-static data member has abstract class type 'Abstract'}}
  Abstract a;
  // expected-error@+1 {{non-static data member has abstract class type 'Abstract'}}
  Abstract as[2];
  Y* py;
  Y& ry;
  Abstract* pa;
  static Y sy;
  static Abstract sa;
  Complete c;
};

struct Self {
  // expected-error@+1 {{non-static data member has incomplete type 'Self'}}
  Self s;
  Self* next;
};

struct Flexible {
  int n;
  int tail[];
};

template <class T>
struct NonDependent {
  // expected-error@+1 {{non-static data member has incomplete type 'Y'}}
  Y y;
  T t;
};

NonDependent<int> nd1;
NonDependent<char> nd2;

template <class T>
struct Dependent {
  // expected-error@+1 {{non-static data member has incomplete type 'Y'}}
  T t;
};

Dependent<Abstract>* pointer_to_dependent;

void use() {
  // expected-note@+1 {{in instantiation of template class 'Dependent<Y>' requested here}}
  Dependent<Y> dy;
  Dependent<Complete> dc;
}
