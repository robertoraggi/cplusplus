// RUN: %cxx -verify -fsyntax-only %s

namespace api {
struct Plain {};
template <class T>
struct Item {};
struct Owner {
  template <class T>
  struct Item {};
};
}  // namespace api

template <class T>
using Qualified = typename api::template Item<T>;
template <class T>
using Dependent = typename T::template Item<int>;

static_assert(__is_same(Qualified<short>, api::Item<short>));
static_assert(__is_same(Dependent<api::Owner>, api::Owner::Item<int>));

template <class T>
// expected-error@+1 {{'Missing' does not name a type template}}
auto missing() -> Missing<T>;
template <class T>
// expected-error@+1 {{'Missing' does not name a type template}}
auto qualified() -> api::Missing<T>;
template <class T>
// expected-error@+1 {{'Missing' does not name a type template}}
auto member() -> api::Plain::Missing<T>;
template <class T>
// expected-error@+1 {{no member named 'missing' in 'api'}}
auto unknown_scope() -> api::missing::Item<T>;

template <class T>
// expected-error@+1 {{'Missing' does not name a type template}}
using Absent = typename api::template Missing<T>;
template <class T>
// expected-error@+1 {{'Plain' does not name a type template}}
using Bad = typename api::template Plain<T>;
