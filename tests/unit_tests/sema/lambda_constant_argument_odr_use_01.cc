// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// expected-no-diagnostics

template <unsigned N>
struct Buffer {
  int values[N];
};

template <auto N>
using Alias = Buffer<N>;

template <auto N>
constexpr auto constant() {
  return N;
}

constexpr int uncaptured() {
  constexpr unsigned extent = 2;
  return [] {
    Buffer<extent> buffer{{3, 5}};
    int values[extent]{7, 11};
    return buffer.values[1] + values[1];
  }();
}

static_assert(uncaptured() == 16);

constexpr int captureDefaults() {
  constexpr int extent = 2;
  auto copy = [=] {
    Buffer<true ? (extent) : (extent)> buffer{{3, 5}};
    return buffer.values[1];
  };
  auto reference = [&] {
    return [] {
      Alias<extent> buffer{{7, 11}};
      return buffer.values[1];
    }();
  };
  return copy() + reference();
}

static_assert(captureDefaults() == 16);

constexpr int integralContexts() {
  const int width = 2;
  return [] {
    struct Bits {
      unsigned int value : width;
    };
    enum Value { two = width };
    alignas(width) char aligned = Bits{two}.value;
    switch (aligned) {
      case width:
        return constant<width>();
      default:
        return 0;
    }
  }();
}

static_assert(integralContexts() == 2);

template <int N>
constexpr auto makeReader() {
  constexpr int extent = N;
  return [extent](auto extra) {
    Buffer<extent> buffer{{3, 5}};
    int values[extent]{7, 11};
    return buffer.values[1] + values[1] + *&extent + extra;
  };
}

static_assert(makeReader<2>()(3) == 21);

struct Point {
  int x;
};

constexpr int readSubobjects() {
  constexpr int values[]{3, 5};
  constexpr Point point{7};
  return [] { return values[1] + point.x + point.*(&Point::x); }();
}

static_assert(readSubobjects() == 19);

struct Key {
  int value;
  constexpr Key(int value) : value(value) {}
};

template <Key key>
struct KeyValue {
  static constexpr int value = key.value;
};

template <auto... values>
constexpr int sum() {
  return (values + ...);
}

constexpr int classConversionAndPack() {
  constexpr int first = 5;
  constexpr int second = 7;
  return [] { return KeyValue<first>::value + sum<first, second>(); }();
}

static_assert(classConversionAndPack() == 17);

struct Types {
  template <int N>
  using Tag = Buffer<N>;
};

constexpr int qualifiedDependentArgument() {
  constexpr int extent = 2;
  return []<class T> {
    typename T::template Tag<extent> buffer{{3, 5}};
    return buffer.values[1];
  }.template operator()<Types>();
}

static_assert(qualifiedDependentArgument() == 5);

struct Reader {
  template <class T, T extent>
  constexpr int get() const {
    return extent;
  }
};

template <auto extent>
constexpr int argumentValue = extent;

template <const int& argument>
constexpr int referencedValue() {
  return argument;
}

constexpr int stable = 13;

constexpr int memberAndVariableTemplates() {
  constexpr int extent = 7;
  constexpr const int& reference = stable;
  auto read = []<class T>(T object) {
    return object.template get<int, extent>() + argumentValue<extent> +
           referencedValue<reference>();
  };
  return read(Reader{});
}

static_assert(memberAndVariableTemplates() == 27);
