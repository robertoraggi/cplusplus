// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

namespace api {
struct Arg {};
inline namespace v1 {
inline namespace detail {
void local(Arg);
}
}  // namespace v1
}  // namespace api

namespace external {
inline namespace abi {
using Size = long;
void imported(api::Arg);
}  // namespace abi
}  // namespace external

namespace api {
using namespace external::abi;
using Size = int;
}  // namespace api

static_assert(__is_same(api::Size, int));

void test(api::Arg arg) {
  local(arg);
  api::imported(arg);
}

template <class T>
concept HasImported = requires(T arg) { imported(arg); };

static_assert(!HasImported<api::Arg>);
