// clang-format off
// RUN: %cxx -std=c++20 -target aarch64-linux -S -emit-llvm %s -o - | %filecheck %s

template <class V>
struct View {
  struct Outer;
};

template <class V>
struct View<V>::Outer {
  struct value_type;
};

template <class V>
struct View<V>::Outer::value_type {
  V value;
  V get() const;
  template <class U>
  struct Member;
};

template <class V>
V View<V>::Outer::value_type::get() const {
  return value;
}

template <class V>
template <class U>
struct View<V>::Outer::value_type::Member {
  U member;
  U get();
};

template <class V>
template <class U>
U View<V>::Outer::value_type::Member<U>::get() {
  return member;
}

template <>
struct View<char>::Outer::value_type {
  int special;
  int get();
};

int View<char>::Outer::value_type::get() { return special; }

int use(View<int>::Outer::value_type& value,
        View<int>::Outer::value_type::Member<long>& member) {
  return value.get() + int(member.get());
}

// CHECK-DAG: define dso_local i32 @_ZN4ViewIcE5Outer10value_type3getEv(
// CHECK-DAG: define dso_local i32 @_Z3useRN4ViewIiE5Outer10value_typeERNS2_6MemberIlEE(
// CHECK-DAG: define linkonce_odr dso_local i32 @_ZNK4ViewIiE5Outer10value_type3getEv(
// CHECK-DAG: define linkonce_odr dso_local i64 @_ZN4ViewIiE5Outer10value_type6MemberIlE3getEv(
