// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-unknown-linux-gnu -emit-llvm %s -o - | %filecheck %s

template <class T, bool = __is_trivially_destructible(T)>
struct Destruct;

template <class T>
struct Destruct<T, false> {
  constexpr Destruct() noexcept : engaged(false) {}
  ~Destruct() {}
  union {
    char empty;
    T value;
  };
  bool engaged;
};

template <class T>
struct Destruct<T, true> {
  constexpr Destruct() noexcept : engaged(false) {}
  union {
    char empty;
    T value;
  };
  bool engaged;
};

template <class T, bool = __is_reference(T)>
struct Storage : Destruct<T> {
  using Base = Destruct<T>;
  using Base::Base;
};

template <class T>
struct Storage<T, true> {
  constexpr Storage() noexcept {}
};

template <class T, bool = __is_trivially_copyable(T)>
struct Copy : Storage<T> {
  using Storage<T>::Storage;
};

template <class T>
struct Copy<T, false> : Storage<T> {
  using Storage<T>::Storage;
  __attribute__((abi_tag("tag"))) Copy() = default;
  Copy(const Copy&) {}
  Copy(Copy&&) = default;
};

template <class T, bool = __is_trivially_copyable(T)>
struct Move : Copy<T> {
  using Copy<T>::Copy;
};

template <class T>
struct Move<T, false> : Copy<T> {
  using Copy<T>::Copy;
  Move() = default;
  Move(const Move&) = default;
  Move(Move&&) {}
};

template <class T>
struct Holder : Move<T> {
  constexpr Holder() noexcept {}
};

struct Value {
  Value();
  Value(const Value&);
  ~Value();
  int v;
};

Holder<Value> make() { return Holder<Value>(); }

// CHECK-NOT: @{{[-a-zA-Z$._0-9]*}}CI2
// CHECK-DAG: define linkonce_odr {{(dso_local )?(ptr|void)}} @_ZN4MoveI5ValueLb0EEC2Ev(
// CHECK-DAG: define linkonce_odr {{(dso_local )?(ptr|void)}} @_ZN4CopyI5ValueLb0EEC2B3tagEv(
// CHECK-DAG: define linkonce_odr {{(dso_local )?(ptr|void)}} @_ZN7StorageI5ValueLb0EEC2Ev(
// CHECK-DAG: define linkonce_odr {{(dso_local )?(ptr|void)}} @_ZN8DestructI5ValueLb0EEC2Ev(
