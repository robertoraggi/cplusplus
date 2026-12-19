// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// RUN: %cxx -std=c++17 -verify -fsyntax-only %s
// expected-no-diagnostics

namespace Outer::Inner {
struct Record {
  friend constexpr int get(const Record&);
};
}

using namespace Outer;

constexpr int Inner::get(const Record&);

namespace Outer::Inner {
constexpr int get(const Record&) { return 42; }
}

template <class T>
constexpr int read(const T& record) {
  return get(record);
}

static_assert(read(Inner::Record{}) == 42);
