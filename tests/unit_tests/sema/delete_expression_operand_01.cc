// RUN: %cxx -verify -fsyntax-only %s

struct S {
  int x;
};

enum E { e };

void f(int);

void notPointers(int i, double d, E x, decltype(nullptr) n, int S::*m,
                 void (S::*mf)(), void (*fp)(int)) {
  delete i;   // expected-error {{operand of type 'int' is not a pointer to object type}}
  delete d;   // expected-error {{operand of type 'double' is not a pointer to object type}}
  delete x;   // expected-error {{operand of type 'E' is not a pointer to object type}}
  delete n;   // expected-error {{operand of type 'decltype(nullptr)' is not a pointer to object type}}
  delete m;   // expected-error {{operand of type 'int S::*' is not a pointer to object type}}
  delete mf;  // expected-error {{operand of type 'void (S::*)()' is not a pointer to object type}}
  delete fp;  // expected-error {{operand of type 'void (*)(int)' is not a pointer to object type}}
  delete f;   // expected-error {{operand of type 'void (*)(int)' is not a pointer to object type}}
  delete 0;   // expected-error {{operand of type 'int' is not a pointer to object type}}
}

void pointersToVoid(void* p, const void* q) {
  delete p;  // expected-error {{operand of type 'void*' is not a pointer to object type}}
  delete q;  // expected-error {{operand of type 'const void*' is not a pointer to object type}}
}

void pointersToObjects(S* p, const S* c, volatile S* v, int (*a)[3], S& r,
                       S* const& cr, int parameter[3]) {
  delete p;
  delete c;
  delete v;
  delete a;
  delete[] a;
  delete &r;
  delete cr;
  delete static_cast<S*&&>(p);
  delete (p);
  delete[] (p);
  delete parameter;
  int local[3];
  delete local;
  delete (S*)0;
}
