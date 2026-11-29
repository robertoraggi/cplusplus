// RUN: %cxx -verify -fsyntax-only %s

// expected-no-diagnostics

constexpr const char* quoted = R"""(hello "world" )")""";
static_assert(quoted[0] == 'h');
static_assert(quoted[14] == ')');
static_assert(quoted[15] == '"');
static_assert(quoted[16] == '\0');

constexpr const char* empty = R"""()""";
static_assert(empty[0] == '\0');

constexpr const char* nested = R"a"b(x)a"b";
static_assert(nested[0] == 'x' && nested[1] == '\0');

constexpr const char* concat = R"""(ab)""" "cd";
static_assert(concat[0] == 'a' && concat[1] == 'b' && concat[2] == 'c' &&
              concat[3] == 'd' && concat[4] == '\0');
