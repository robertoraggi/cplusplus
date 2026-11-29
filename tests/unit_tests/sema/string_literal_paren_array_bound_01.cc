// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

char a[]("gh");
static_assert(sizeof(a) == 3);

char b[](("ijk"));
static_assert(sizeof(b) == 4);

wchar_t w[](L"wx");
static_assert(sizeof(w) == 3 * sizeof(wchar_t));

constexpr char c[]("cd");
static_assert(c[1] == 'd' && c[2] == 0);

template <class T> constexpr int bound() {
  T local[](("ef"));
  return sizeof(local) / sizeof(T);
}

static_assert(bound<char>() == 3);
static_assert(bound<signed char>() == 3);
