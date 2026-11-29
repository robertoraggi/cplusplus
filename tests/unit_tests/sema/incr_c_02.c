// RUN: %cxx -verify -fsyntax-only -xc %s

struct S;
enum E { a, b };

void f(_Bool flag, void* p, struct S* s, int (*fn)(void), enum E e) {
  ++flag;
  flag++;
  --flag;
  flag--;

  ++p;
  p++;
  (void)(p + 1);
  (void)(fn + 1);

  // expected-error@1 {{'S*' is not a pointer to a completely-defined object type}}
  ++s;
  // expected-error@1 {{'S*' is not a pointer to a completely-defined object type}}
  s--;

  // expected-error@1 {{cannot assign to an rvalue of type 'E'}}
  ++e = a;
  // expected-error@1 {{cannot assign to an rvalue of type 'E'}}
  --e = b;
}
