// RUN: %cxx -std=c++17 -verify -fsyntax-only %s
// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

// expected-no-diagnostics

template <typename T, typename U>
inline constexpr bool is_same_v = false;
template <typename T>
inline constexpr bool is_same_v<T, T> = true;

using size_t = decltype(sizeof(0));

constexpr int operator""_tag(const char*, size_t) { return 1; }
#if __cplusplus >= 202002L
constexpr int operator""_tag(const char8_t*, size_t) { return 2; }
#endif

#if __cplusplus >= 202002L
static_assert(is_same_v<decltype(u8"hi"), const char8_t (&)[3]>);
static_assert(is_same_v<decltype(u8'a'), char8_t>);
static_assert(u8"hi"_tag == 2);
#else
static_assert(is_same_v<decltype(u8"hi"), const char (&)[3]>);
static_assert(is_same_v<decltype(u8'a'), char>);
static_assert(u8"hi"_tag == 1);
#endif
