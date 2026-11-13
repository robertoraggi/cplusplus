// RUN: %cxx -emit-llvm %s -o - | %filecheck %s

struct Operations {
  template <class T> static T apply(T value) { return value + 1; }
};
template int Operations::apply(int);

template <class T> struct Container {
  static T apply(T value) { return value + 2; }
  static T external(T value) { return value + 3; }
  static T specialized(T value) { return value + 4; }
};
template int Container<int>::apply(int);
extern template int Container<int>::external(int);
template <> int Container<int>::specialized(int value) { return value + 5; }
template int Container<int>::specialized(int);

template <class T> struct Box {
  static int get() { return 0; }
};
template <> int Box<int>::get();
template <> int Box<int>::get() { return 1; }
template <> inline int Box<char>::get();
template <> int Box<char>::get() { return 2; }

int entry(int value) { return Container<int>::external(value) + Box<char>::get(); }

// The definitions are emitted even without calls. The extern declaration
// suppresses only its selected member. The specialization keeps normal linkage.
// CHECK-DAG: define weak_odr i32 @_ZN10Operations5applyIiEET_S1_(i32
// CHECK-DAG: define weak_odr i32 @_ZN9ContainerIiE5applyEi(i32
// CHECK-DAG: define i32 @_ZN9ContainerIiE11specializedEi(i32
// CHECK-DAG: declare i32 @_ZN9ContainerIiE8externalEi(i32
// CHECK-DAG: define i32 @_ZN3BoxIiE3getEv()
// CHECK-DAG: define linkonce_odr i32 @_ZN3BoxIcE3getEv()
