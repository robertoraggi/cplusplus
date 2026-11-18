// RUN: %cxx -verify -fsyntax-only %s

template <class>
concept Visible = true;

namespace api {
inline namespace v1 {
template <class T, class U = int>
concept Fits = sizeof(T) <= sizeof(U);
}
}  // namespace api
namespace alias = api;

api::Fits<> auto count = 1;
alias::Fits<long> decltype(auto) value = 1;
template <api::Fits<> T>
struct Tagged {};
Tagged<int> tag;
template <class T>
concept Returns = requires(T t) {
  { t } -> alias::Fits<>;
};
static_assert(Returns<int>);
struct Wide { int words[8]; };
static_assert(!Returns<Wide>);

namespace shadow {
using Visible = int;
}
shadow::Visible named = 1;
// expected-error@+1 {{'Visible' does not name a concept}}
shadow::Visible auto wrong = 1;
// expected-error@+1 {{lookup for 'missing' finds no declaration}}
missing::Visible auto bad = 1;
// expected-error@+1 {{lookup for 'missing' finds no declaration}}
template <missing::Visible T>
struct Bad;
template <class T>
concept Missing = requires(T t) {
  // expected-error@+1 {{lookup for 'missing' finds no declaration}}
  { t } -> missing::Visible;
};

namespace first {
template <class>
concept Match = true;
}
namespace second {
template <class>
concept Match = true;
}
namespace both {
using namespace first;
using namespace second;
}
// expected-error@+1 {{reference to 'Match' is ambiguous}}
both::Match auto ambiguous = 1;
// expected-error@+1 {{reference to 'Match' is ambiguous}}
template <both::Match<> T>
struct Ambiguous;
