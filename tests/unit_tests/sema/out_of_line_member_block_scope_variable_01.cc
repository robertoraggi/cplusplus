// RUN: %cxx -fsyntax-only -dump-symbols %s | %filecheck %s

template <class T>
struct X {
  int plain();
  template <class U>
  int member(U);
};

X<int> early;

template <class T>
int X<T>::plain() {
  int local = 1;
  return local;
}

template <class T>
template <class U>
int X<T>::member(U) {
  int local = 2;
  return local;
}

int use() { return early.plain() + early.member(1); }

// CHECK:      class X<int>
// CHECK:        function int plain()
// CHECK-NEXT:     parameters
// CHECK-NEXT:       block
// CHECK-NEXT: {{^ +}}variable int local
// CHECK:        template function int member(type-param<0, 1>)
// CHECK-NEXT:     parameter typename<0, 1> U
// CHECK-NEXT:     parameters
// CHECK-NEXT:       parameter type-param<0, 1>
// CHECK-NEXT:       block
// CHECK-NEXT: {{^ +}}variable int local
