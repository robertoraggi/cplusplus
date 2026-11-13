// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

struct Specialized {
  template <class T> void apply() {
    static_assert(sizeof(T) == 0, "specialized member template");
  }
};
template <> void Specialized::apply<int>();
extern template void Specialized::apply<int>();
template void Specialized::apply<int>();

template <class T> struct SpecializedMembers {
  void apply() { static_assert(sizeof(T) == 0, "specialized member"); }
  void defined();
};
template <class T> void SpecializedMembers<T>::defined() {
  static_assert(sizeof(T) == 0, "specialized out-of-class member");
}
template <> void SpecializedMembers<int>::apply();
template <> void SpecializedMembers<int>::defined() {}
extern template void SpecializedMembers<int>::apply();
template void SpecializedMembers<int>::apply();
template struct SpecializedMembers<int>;
void use_specializations(SpecializedMembers<int>& object) {
  object.apply();
  object.defined();
}

template <class T> struct Value {
  constexpr int get() const { static_assert(sizeof(T) == 0); return 1; }
};
template <> constexpr int Value<int>::get() const { return 2; }
template int Value<int>::get() const;
static_assert(Value<int>{}.get() == 2);
