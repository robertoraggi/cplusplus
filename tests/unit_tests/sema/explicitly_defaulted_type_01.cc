// RUN: %cxx -std=c++26 -fsyntax-only -verify %s

struct Accepted {
  Accepted() = default;
  Accepted(Accepted&) = default;
  Accepted(Accepted&&) noexcept = default;
  Accepted& operator=(Accepted&) & = default;
  Accepted& operator=(this Accepted&, Accepted&&) = default;
  ~Accepted() noexcept(false) = default;
};

struct ByValue {
  ByValue& operator=(ByValue) = default;  // expected-error {{the type 'ByValue& (ByValue)' of an explicitly-defaulted special member function differs from the type of the implicit declaration}}
};
struct ReturnType {
  void operator=(const ReturnType&) = default;  // expected-error {{the type 'void (const ReturnType&)' of an explicitly-defaulted special member function differs from the type of the implicit declaration}}
};
struct ConstReturn {
  const ConstReturn& operator=(const ConstReturn&) = default;  // expected-error {{the type 'const ConstReturn& (const ConstReturn&)' of an explicitly-defaulted special member function differs from the type of the implicit declaration}}
};
struct RvalueObject {
  RvalueObject&& operator=(const RvalueObject&) && = default;  // expected-error {{the type 'RvalueObject&& (const RvalueObject&) &&' of an explicitly-defaulted special member function differs from the type of the implicit declaration}}
};
struct ConstFunction {
  ConstFunction& operator=(const ConstFunction&) const = default;  // expected-error {{the type 'ConstFunction& (const ConstFunction&) const' of an explicitly-defaulted special member function differs from the type of the implicit declaration}}
};
struct ConstRvalue {
  ConstRvalue(const ConstRvalue&&) = default;  // expected-error {{the type 'void (const ConstRvalue&&)' of an explicitly-defaulted special member function differs from the type of the implicit declaration}}
};
struct Volatile {
  Volatile(const volatile Volatile&);
};
Volatile::Volatile(const volatile Volatile&) = default;  // expected-error {{the type 'void (const volatile Volatile&)' of an explicitly-defaulted special member function differs from the type of the implicit declaration}}

struct NonConstSource {
  NonConstSource(NonConstSource&);
};
struct HoldsNonConstSource {
  NonConstSource member;
  HoldsNonConstSource(const HoldsNonConstSource&) = default;
};
static_assert(!__is_constructible(HoldsNonConstSource, const HoldsNonConstSource&));

template <class T>
struct Template {
  Template(const Template&);
  Template<T>& operator=(const Template<T>&);
};
template <class T>
Template<T>::Template(const Template&) = default;
template <class T>
Template<T>& Template<T>::operator=(const Template<T>&) = default;
void instantiate(Template<int>& source) {
  Template<int> copy(source);
  copy = source;
}
