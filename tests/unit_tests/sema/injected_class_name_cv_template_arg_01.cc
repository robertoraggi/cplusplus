// RUN: %cxx -verify -fsyntax-only %s

template <typename T, typename U>
inline constexpr bool is_same_v = false;
template <typename T>
inline constexpr bool is_same_v<T, T> = true;

namespace detail {
template <typename BasicJsonType>
struct iter_impl {
  using value_type = BasicJsonType;
};
}  // namespace detail

template <template <typename> class TT>
struct takes_template {};

template <typename T>
class basic_json {
  template <typename BasicJsonType>
  using iter_impl = ::detail::iter_impl<BasicJsonType>;

 public:
  using iterator = iter_impl<basic_json>;
  using const_iterator = iter_impl<const basic_json>;
  using trailing_const_iterator = iter_impl<basic_json const>;
  using volatile_iterator = iter_impl<volatile basic_json>;
  using as_template = takes_template<basic_json>;
  using bad_template =
      takes_template<const basic_json>;  // expected-error {{template argument does not match the form of its template parameter}}
};

static_assert(is_same_v<basic_json<int>::iterator,
                        detail::iter_impl<basic_json<int>>>);
static_assert(is_same_v<basic_json<int>::const_iterator,
                        detail::iter_impl<const basic_json<int>>>);
static_assert(is_same_v<basic_json<int>::trailing_const_iterator,
                        detail::iter_impl<const basic_json<int>>>);
static_assert(is_same_v<basic_json<int>::volatile_iterator,
                        detail::iter_impl<volatile basic_json<int>>>);
static_assert(is_same_v<basic_json<int>::const_iterator::value_type,
                        const basic_json<int>>);
