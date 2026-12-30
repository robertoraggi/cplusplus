// RUN: %cxx -std=c++26 -fsyntax-only -verify %s

template <class T>
T&& declval();
template <class T>
T prvalue();

struct Base {};
struct Derived : Base {};
struct Value {
  Value(int);
};

template <class T, class U>
constexpr bool same = __is_same(T, U);

template <class T, class U>
using Selected = decltype(false ? declval<T>() : declval<U>());
static_assert(same<Selected<Value&, const Value&>, const Value&>);
static_assert(same<Selected<Value&, Value&&>, Value>);
static_assert(same<Selected<const Value&, Value&&>, const Value>);
static_assert(same<Selected<Value&, const Value&&>, const Value>);
static_assert(same<Selected<int&, const int&>, const int&>);
static_assert(same<Selected<const int&, volatile int&>, int>);
static_assert(same<Selected<Derived&, const Base&>, const Base&>);
static_assert(same<Selected<int (&)[3], const int (&)[3]>, const int (&)[3]>);

static_assert(same<decltype(false ? declval<Value&>() : prvalue<const Value>()),
                   const Value>);
static_assert(same<decltype(false ? prvalue<const Value>() : declval<Value&>()),
                   const Value>);
static_assert(
    same<decltype(false ? prvalue<Value>() : prvalue<const Value>()),
         const Value>);
static_assert(
    same<decltype(false ? prvalue<const Value>() : prvalue<Value>()),
         const Value>);
static_assert(same<decltype(false ? prvalue<const Value>() : 1), const Value>);
static_assert(same<decltype(false ? 1 : declval<Value&>()), Value>);
static_assert(
    same<decltype(false ? declval<Derived&>() : prvalue<const Base>()),
         const Base>);
static_assert(same<decltype(false ? prvalue<Derived>() : prvalue<Base>()), Base>);

using Unrelated = decltype(false ? prvalue<const Value>() : prvalue<volatile Value>());  // expected-error {{left operand to ? is 'const Value', but right operand is of type 'volatile Value'}}

struct Unmovable {
  Unmovable();
  Unmovable(const Unmovable&) = delete;
};
Unmovable select(bool first) { return first ? Unmovable() : Unmovable(); }
