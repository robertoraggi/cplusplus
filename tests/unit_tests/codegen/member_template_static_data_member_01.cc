// RUN: %cxx --target=aarch64-apple-darwin -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=aarch64-apple-darwin -emit-llvm %s -o - | %filecheck --check-prefix=TYPE-ONLY %s

int reg();

template <class B>
struct Factory {
  template <class T>
  struct Register {
    static bool registered;
    bool get() const { return registered; }
  };
};

template <class B>
template <class T>
bool Factory<B>::Register<T>::registered = reg();

struct Foo : Factory<int>::Register<Foo> {};

bool use() {
  Foo f;
  return f.get();
}

template <class T>
struct Bound {
  static int values[];
};

template <class T>
int Bound<T>::values[] = {int(sizeof(T)), 2, 3};

unsigned long size() { return sizeof(Bound<char>::values); }

// CHECK-DAG: @_ZN7FactoryIiE8RegisterI3FooE10registeredE = linkonce_odr {{.*}}global i8 0
// CHECK-DAG: @_ZGVN7FactoryIiE8RegisterI3FooE10registeredE = linkonce_odr {{.*}}global i64 0
// CHECK: define {{.*}}i64 @_Z4sizev()
// CHECK: store i64 12
// CHECK: define internal void @__cxx_global_var_init()
// CHECK: load i8, ptr @_ZGVN7FactoryIiE8RegisterI3FooE10registeredE
// CHECK: call {{.*}}i32 @_Z3regv()
// CHECK: store i8 {{.*}}, ptr @_ZN7FactoryIiE8RegisterI3FooE10registeredE

// TYPE-ONLY-NOT: _ZN5BoundIcE
// TYPE-ONLY: define {{.*}}i64 @_Z4sizev()
// TYPE-ONLY-NOT: _ZN5BoundIcE
