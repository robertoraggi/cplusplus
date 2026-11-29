// RUN: %cxx -std=c++26 -fsyntax-only %s

#include <meta>

using namespace std::meta;

template <class T>
struct Declared;
template <class T>
struct Defined {
  T v;
};
template <class T>
struct NeverInstantiated {
  static_assert(sizeof(T) == 0);
};
template <class T>
  requires(sizeof(T) > 1)
struct Constrained {};

static_assert(substitute(^^Declared, {^^int}) == ^^Declared<int>);
static_assert(!is_complete_type(substitute(^^Declared, {^^long})));

constexpr info notInstantiated = substitute(^^NeverInstantiated, {^^int});
static_assert(notInstantiated == ^^NeverInstantiated<int>);

static_assert(!can_substitute(^^Constrained, {^^char}));
static_assert(substitute(^^Constrained, {^^long}) == ^^Constrained<long>);

constexpr info laterSpelling = substitute(^^Declared, {^^char});
template <>
struct Declared<char> {
  int c;
};
static_assert(laterSpelling == ^^Declared<char>);
static_assert(is_complete_type(laterSpelling));

static_assert(is_complete_type(substitute(^^Defined, {^^int})));
static_assert(type_of(nonstatic_data_members_of(substitute(^^Defined, {^^int}),
                                                access_context::unchecked())[0]) ==
              ^^int);

consteval {
  define_aggregate(substitute(^^Declared, {^^int}),
                   {data_member_spec(^^int, {.name = "v"})});
}
static_assert(Declared<int>{2}.v == 2);

consteval {
  define_aggregate(substitute(^^Defined, {^^short}),
                   {data_member_spec(^^long, {.name = "w"})});
}
static_assert(Defined<short>{3}.w == 3);
static_assert(sizeof(Defined<short>) == sizeof(long));
