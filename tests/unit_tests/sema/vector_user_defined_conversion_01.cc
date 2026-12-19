// RUN: %cxx -std=c++26 --target=x86_64-linux-gnu -verify -fsyntax-only %s
// expected-no-diagnostics

#ifdef NEON
using Bytes = unsigned char __attribute__((neon_vector_type(16)));
#else
using Bytes = unsigned char __attribute__((vector_size(16)));
#endif

template <class T>
struct Register {
  T value;

  Register(T v) : value(v) {}
  operator const T&() const { return value; }
  operator T&() { return value; }
};

template <class T>
struct Mask : Register<T> {
  Mask(T v) : Register<T>(v) {}

  Mask operator&(const Mask& other) const {
    const T& lhs = *this;
    const T& rhs = other;
    return lhs & rhs;
  }
};

template <class T>
T copy_through_mask(T value, T bits) {
  Mask<T> mask = value;
  return mask & bits;
}

template Bytes copy_through_mask(Bytes, Bytes);

template <class To, class From>
concept Implicit = requires(From from, void (*accept)(To)) { accept(from); };

struct Explicit {
  explicit operator Bytes() const;
};

struct ThroughBytes {
  operator Bytes() const;
};

struct ExplicitMask {
  explicit ExplicitMask(Bytes);
};

static_assert(Implicit<Mask<Bytes>, Bytes>);
static_assert(Implicit<Bytes, const Mask<Bytes>&>);
static_assert(Implicit<Bytes&, Mask<Bytes>&>);
static_assert(!Implicit<Bytes&, const Mask<Bytes>&>);
static_assert(!Implicit<Bytes, Explicit>);
static_assert(!Implicit<ExplicitMask, Bytes>);
static_assert(!Implicit<Mask<Bytes>, ThroughBytes>);
static_assert(!Implicit<bool, Mask<Bytes>>);

Bytes direct(const Explicit& from) { return Bytes(from); }
ExplicitMask direct(Bytes from) { return ExplicitMask(from); }
