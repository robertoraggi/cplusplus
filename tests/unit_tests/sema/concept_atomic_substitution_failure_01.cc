// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

struct empty {};

template <class T>
concept addable = sizeof(T{} + T{}) > 0;

static_assert(addable<int>);
static_assert(!addable<empty>);

template <class T>
concept addable_comma = (T{} + T{}, true);

static_assert(addable_comma<int>);
static_assert(!addable_comma<empty>);

template <class T>
concept has_value = (T::value == 1);

static_assert(!has_value<int>);

template <class T>
constexpr int kind() {
  if constexpr (addable<T>)
    return 1;
  else
    return 0;
}

static_assert(kind<int>() == 1);
static_assert(kind<empty>() == 0);
