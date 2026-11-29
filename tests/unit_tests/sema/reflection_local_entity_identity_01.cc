// RUN: %cxx -std=c++26 -fsyntax-only %s

#include <meta>

constexpr auto declaredThenDefined = [] {
  struct L;
  constexpr auto r = ^^L;
  struct L {
    int x;
  };
  return (r == ^^L) && std::meta::is_complete_type(r);
};
static_assert(declaredThenDefined());

constexpr auto firstMention = [] {
  struct L* p = nullptr;
  constexpr auto r = ^^L;
  struct L {
    int x;
  };
  return (r == ^^L) && std::meta::is_complete_type(r);
};
static_assert(firstMention());

constexpr auto parameterFirstMention = [] {
  int g(struct Q*);
  constexpr auto r = ^^Q;
  struct Q {
    int x;
  };
  return (r == ^^Q) && std::meta::is_complete_type(r);
};
static_assert(parameterFirstMention());

constexpr auto opaqueEnum = [] {
  enum E : int;
  constexpr auto r = ^^E;
  enum E : int { a };
  return (r == ^^E) && std::meta::is_complete_type(r);
};
static_assert(opaqueEnum());

constexpr auto enumerator = [] {
  enum E { a };
  constexpr auto r = ^^a;
  return r == ^^a;
};
static_assert(enumerator());

constexpr auto nestedLambda = [] {
  return [] {
    struct L;
    constexpr auto r = ^^L;
    struct L {
      int x;
    };
    return (r == ^^L) && std::meta::is_complete_type(r);
  }();
};
static_assert(nestedLambda());

constexpr auto genericLambda = [](auto) {
  struct L;
  constexpr auto r = ^^L;
  struct L {
    int x;
  };
  return (r == ^^L) && std::meta::is_complete_type(r);
};
static_assert(genericLambda(0));

consteval int definedByNestedBlock() {
  struct L;
  consteval {
    std::meta::define_aggregate(^^L, {std::meta::data_member_spec(^^int, {.name = "x"})});
  }
  return sizeof(L);
}
static_assert(definedByNestedBlock() == sizeof(int));

consteval {
  struct L;
  constexpr auto r = ^^L;
  consteval {
    std::meta::define_aggregate(r, {std::meta::data_member_spec(^^int, {.name = "x"})});
  }
  if (!std::meta::is_complete_type(^^L)) throw 1;
  if (sizeof(L) != sizeof(int)) throw 2;
}
