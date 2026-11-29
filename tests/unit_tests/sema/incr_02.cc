// RUN: %cxx -verify -fsyntax-only %s

struct S;

template <typename T>
struct Box {
  T value;
};

void f(bool b, void* p, S* s, Box<int>* box, int (*fn)()) {
  // expected-error@1 {{cannot increment a value of type 'bool'}}
  ++b;
  // expected-error@1 {{cannot increment a value of type 'bool'}}
  b++;
  // expected-error@1 {{cannot decrement a value of type 'bool'}}
  --b;

  // expected-error@1 {{'void*' is not a pointer to a completely-defined object type}}
  ++p;
  // expected-error@1 {{'void*' is not a pointer to a completely-defined object type}}
  p--;
  // expected-error@1 {{'void*' is not a pointer to a completely-defined object type}}
  p += 1;

  // expected-error@1 {{'S*' is not a pointer to a completely-defined object type}}
  s++;
  // expected-error@1 {{'S*' is not a pointer to a completely-defined object type}}
  (void)(s + 1);
  // expected-error@1 {{'S*' is not a pointer to a completely-defined object type}}
  (void)(s - s);

  // expected-error@1 {{'int (*)()' is not a pointer to a completely-defined object type}}
  (void)(fn + 1);

  ++box;
  box++;
  box += 2;
  (void)(box - box);
}
