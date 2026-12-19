// RUN: %cxx -verify -fsyntax-only -std=c++20 %s

struct Incomplete;

template <class T>
int argument(T* object) {
  return object->get();  // expected-error {{no member named 'get' in type 'Incomplete'}}
}

template <class T>
int constructed(T* object) {
  return object->get();  // expected-error {{no member named 'get' in type 'Incomplete'}}
}

template <class T>
int aggregated(T* object) {
  return object->get();  // expected-error {{no member named 'get' in type 'Incomplete'}}
}

template <class T>
int defaulted(T* object) {
  return object->get();  // expected-error {{no member named 'get' in type 'Incomplete'}}
}

void call(int = argument((Incomplete*)nullptr));  // expected-note {{in instantiation of function template specialization 'argument<Incomplete>' requested here}}

void useCall() { call(); }

struct Constructed {
  int number = constructed((Incomplete*)nullptr);  // expected-note {{in instantiation of function template specialization 'constructed<Incomplete>' requested here}}
  Constructed() {}
};

struct Aggregate {
  int number = aggregated((Incomplete*)nullptr);  // expected-note {{in instantiation of function template specialization 'aggregated<Incomplete>' requested here}}
};

Aggregate aggregate{};

struct Defaulted {
  int number = defaulted((Incomplete*)nullptr);  // expected-note {{in instantiation of function template specialization 'defaulted<Incomplete>' requested here}}
  Defaulted() = default;
};

Defaulted object;
