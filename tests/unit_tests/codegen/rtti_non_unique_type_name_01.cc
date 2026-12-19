// RUN: %cxx --target=arm64-apple-macosx -std=c++17 -emit-llvm -S %s -o - | %filecheck %s --check-prefixes=CHECK,NONUNIQUE
// RUN: %cxx --target=x86_64-apple-macosx -std=c++17 -emit-llvm -S %s -o - | %filecheck %s --check-prefixes=CHECK,UNIQUE
// RUN: %cxx --target=aarch64-linux-gnu -std=c++17 -emit-llvm -S %s -o - | %filecheck %s --check-prefixes=CHECK,UNIQUE
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx -std=c++17 -S -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,NONUNIQUE %}
// RUN: %if llvm-clang %{ %llvm_clang --target=x86_64-apple-macosx -std=c++17 -S -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,UNIQUE %}
// RUN: %if llvm-clang %{ %llvm_clang --target=aarch64-linux-gnu -std=c++17 -S -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,UNIQUE %}

namespace std {
class type_info;
}

struct Base {
  virtual ~Base();
};

Base::~Base() {}

template <class T>
struct Derived : Base {};

struct Plain {};

struct Anchored {
  virtual void anchor();
};

void Anchored::anchor() {}

namespace {
struct Local {};
}  // namespace

template <class T>
struct Instantiated {
  virtual void f() {}
};

template struct Instantiated<char>;

const std::type_info& derived() { return typeid(Derived<int>); }
const std::type_info& plain() { return typeid(Plain); }
const std::type_info& anchored() { return typeid(Anchored); }
const std::type_info& local() { return typeid(Local); }

// NONUNIQUE-DAG: @_ZTI7DerivedIiE = linkonce_odr hidden constant {{.*}} ptr inttoptr (i64 add (i64 ptrtoint (ptr @_ZTS7DerivedIiE to i64), i64 -9223372036854775808) to ptr), ptr @_ZTI4Base }
// NONUNIQUE-DAG: @_ZTS7DerivedIiE = linkonce_odr hidden constant
// NONUNIQUE-DAG: @_ZTI5Plain = linkonce_odr hidden constant {{.*}} ptr inttoptr (i64 add (i64 ptrtoint (ptr @_ZTS5Plain to i64), i64 -9223372036854775808) to ptr) }
// NONUNIQUE-DAG: @_ZTS5Plain = linkonce_odr hidden constant
// UNIQUE-DAG: @_ZTI7DerivedIiE = linkonce_odr {{(dso_local )?}}constant {{.*}} ptr @_ZTS7DerivedIiE, ptr @_ZTI4Base }
// UNIQUE-DAG: @_ZTS7DerivedIiE = linkonce_odr {{(dso_local )?}}constant
// UNIQUE-DAG: @_ZTI5Plain = linkonce_odr {{(dso_local )?}}constant {{.*}} ptr @_ZTS5Plain }
// UNIQUE-DAG: @_ZTS5Plain = linkonce_odr {{(dso_local )?}}constant
// NONUNIQUE-DAG: @_ZTI12InstantiatedIcE = weak_odr constant {{.*}} ptr inttoptr (i64 add (i64 ptrtoint (ptr @_ZTS12InstantiatedIcE to i64), i64 -9223372036854775808) to ptr) }
// NONUNIQUE-DAG: @_ZTS12InstantiatedIcE = weak_odr constant
// UNIQUE-DAG: @_ZTI12InstantiatedIcE = weak_odr {{(dso_local )?}}constant {{.*}} ptr @_ZTS12InstantiatedIcE }
// UNIQUE-DAG: @_ZTS12InstantiatedIcE = weak_odr {{(dso_local )?}}constant
// CHECK-DAG: @_ZTI8Anchored = {{(dso_local )?}}constant {{.*}} ptr @_ZTS8Anchored }
// CHECK-DAG: @_ZTS8Anchored = {{(dso_local )?}}constant
// CHECK-DAG: @_ZTIN12_GLOBAL__N_15LocalE = internal constant {{.*}} ptr @_ZTSN12_GLOBAL__N_15LocalE }
// CHECK-DAG: @_ZTSN12_GLOBAL__N_15LocalE = internal constant
