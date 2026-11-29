// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

#include <initializer_list>

struct DeviceVector {
  DeviceVector(double, double);
};

// expected-note@+1 {{candidate function not viable: no known conversion from initializer list to 'DeviceVector&' for argument 1}}
void sum(DeviceVector&);

template <class T>
// expected-note@+1 {{candidate function not viable: no known conversion from initializer list to 'DeviceVector&' for argument 1}}
void sumTemplate(DeviceVector&, T);

struct Aggregate {
  int value;
};

// expected-note@+1 {{candidate function not viable: no known conversion from initializer list to 'Aggregate&' for argument 1}}
void aggregate(Aggregate&);

// expected-note@+1 {{candidate function not viable: no known conversion from initializer list to 'int&' for argument 1}}
void scalar(int&);

// expected-note@+1 {{candidate function not viable: no known conversion from initializer list to 'const volatile int (&)[2]' for argument 1}}
void array(const volatile int (&)[2]);

// expected-note@+1 {{candidate function not viable: no known conversion from initializer list to 'std::initializer_list<int>&' for argument 1}}
void list(std::initializer_list<int>&);

void rejectTemporaries(double a, double b) {
  // expected-error@+1 {{no matching function for call to 'sum'}}
  sum({a, b});
  // expected-error@+1 {{no matching function for call to 'sumTemplate'}}
  sumTemplate<double>({a, b}, a);
  // expected-error@+1 {{no matching function for call to 'aggregate'}}
  aggregate({.value = 1});
  // expected-error@+1 {{no matching function for call to 'scalar'}}
  scalar({});
  // expected-error@+1 {{no matching function for call to 'array'}}
  array({1, 2});
  // expected-error@+1 {{no matching function for call to 'list'}}
  list({1, 2});
}

void rejectIndirect(double a, double b) {
  auto function = &sum;
  // expected-error@+1 {{invalid initializer list for parameter of type 'DeviceVector&'}}
  function({a, b});
}

struct Ambiguous {
  // expected-note@-1 {{candidate constructor 'void (const Ambiguous&)'}}
  // expected-note@-2 {{candidate constructor 'void (Ambiguous&&)'}}
  // expected-note@+1 {{candidate constructor 'void (short)'}}
  Ambiguous(short);
  // expected-note@+1 {{candidate constructor 'void (unsigned short)'}}
  Ambiguous(unsigned short);
};

struct Other {
  Other(int);
};

void choose(Ambiguous);  // expected-note {{candidate function}}
void choose(Other);      // expected-note {{candidate function}}
void chooseOnly(Ambiguous);

void rejectAmbiguous() {
  choose({1});  // expected-error {{call to function is ambiguous}}
  // expected-error@+1 {{call to constructor of 'Ambiguous' is ambiguous}}
  chooseOnly({1});
}

struct Proxy {
  operator short() const;
  operator unsigned short() const;
};

void takesInt(int);

void rejectAmbiguousElement(Proxy proxy) {
  takesInt({proxy});  // expected-error {{conversion from 'Proxy' to 'int' is ambiguous}}
  auto function = &takesInt;
  function({proxy});  // expected-error {{conversion from 'Proxy' to 'int' is ambiguous}}
}
