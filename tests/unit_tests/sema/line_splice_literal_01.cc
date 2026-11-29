// RUN: %cxx -verify -fsyntax-only %s

// expected-no-diagnostics

constexpr const char* a = "a\
b";
static_assert(a[0] == 'a' && a[1] == 'b' && a[2] == '\0');

constexpr const char* b = "\
hello\n\
world";
static_assert(b[0] == 'h' && b[5] == '\n' && b[6] == 'w' && b[11] == '\0');

constexpr const char* c = "a\\
n";
static_assert(c[0] == 'a' && c[1] == '\n' && c[2] == '\0');

constexpr const char* d = R"(a\
b)";
static_assert(d[0] == 'a' && d[1] == '\\' && d[2] == '\n' && d[3] == 'b' &&
              d[4] == '\0');

constexpr char e = '\
x';
static_assert(e == 'x');

constexpr int n = 12\
34;
static_assert(n == 1234);

#if 0
const char* ignored = R"""(
  ")"
)""";
#endif
