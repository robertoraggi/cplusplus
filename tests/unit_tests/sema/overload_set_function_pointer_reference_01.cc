// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics
// [over.over]/1

template <typename T>
auto declval() -> T&&;

template <bool B, typename T = void>
struct enable_if {};

template <typename T>
struct enable_if<true, T> {
  using type = T;
};

constexpr auto ovl(int x) -> int { return x + 1; }
constexpr auto ovl(double x) -> double { return x + 2.0; }

template <typename A, typename... Rest>
constexpr auto tmpl(int x) -> int {
  return x + static_cast<int>(sizeof...(Rest));
}

struct Host {
  constexpr auto mf(int x) const -> int { return x + 10; }
  constexpr auto mf(double x) const -> double { return x + 20.0; }
  template <typename T>
  constexpr auto tmf(int x) const -> int {
    return x + static_cast<int>(sizeof(T));
  }
};

constexpr auto call_ref_to_fn(int (&fn)(int), int x) -> int { return fn(x); }
constexpr auto call_rref_to_fn(int (&&fn)(int), int x) -> int { return fn(x); }
constexpr auto call_rref_to_fnptr(int (*&&fn)(int), int x) -> int {
  return fn(x);
}
constexpr auto call_cref_to_fnptr(int (*const& fn)(int), int x) -> int {
  return fn(x);
}
constexpr auto call_rref_to_mfnptr(int (Host::*&& fn)(int) const,
                                   const Host& h, int x) -> int {
  return (h.*fn)(x);
}
constexpr auto call_cref_to_mfnptr(int (Host::*const& fn)(int) const,
                                   const Host& h, int x) -> int {
  return (h.*fn)(x);
}

template <typename Fn>
class FnRef;

template <typename Ret, typename... Params>
class FnRef<Ret(Params...)> {
  Ret (*fn_)(Params...) = nullptr;

 public:
  constexpr FnRef() = default;

  template <typename Callable>
  constexpr FnRef(
      Callable&& callable,
      typename enable_if<__is_convertible(
          decltype(declval<Callable>()(declval<Params>()...)), Ret)>::type* =
          nullptr)
      : fn_(callable) {}

  constexpr auto operator()(Params... params) const -> Ret {
    return fn_(params...);
  }
};

constexpr auto invoke_fnref(FnRef<int(int)> cb, int x) -> int { return cb(x); }

template <typename... Args>
constexpr auto invoke_template_addr(int x) -> int {
  return invoke_fnref(&tmpl<Args...>, x);
}

constexpr auto run_checks() -> bool {
  Host h;
  if (call_ref_to_fn(ovl, 5) != 6) return false;
  if (call_rref_to_fn(ovl, 5) != 6) return false;
  if (call_rref_to_fnptr(ovl, 5) != 6) return false;
  if (call_cref_to_fnptr(ovl, 5) != 6) return false;
  if (call_rref_to_fnptr(&ovl, 5) != 6) return false;
  if (call_cref_to_fnptr(&ovl, 5) != 6) return false;

  if (call_ref_to_fn(tmpl<int, char>, 5) != 6) return false;
  if (call_rref_to_fn(tmpl<int, char>, 5) != 6) return false;
  if (call_rref_to_fnptr(tmpl<int, char>, 5) != 6) return false;
  if (call_cref_to_fnptr(tmpl<int, char>, 5) != 6) return false;
  if (call_rref_to_fnptr(&tmpl<int, char>, 5) != 6) return false;
  if (call_cref_to_fnptr(&tmpl<int, char>, 5) != 6) return false;

  if (call_rref_to_mfnptr(&Host::mf, h, 5) != 15) return false;
  if (call_cref_to_mfnptr(&Host::mf, h, 5) != 15) return false;
  if (call_rref_to_mfnptr(&Host::tmf<short>, h, 5) != 7) return false;
  if (call_cref_to_mfnptr(&Host::tmf<short>, h, 5) != 7) return false;

  if (invoke_template_addr<int, char, short>(5) != 7) return false;
  if (invoke_fnref(&tmpl<int>, 5) != 5) return false;

  return true;
}

static_assert(run_checks());
