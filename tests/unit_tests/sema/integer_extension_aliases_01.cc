// RUN: %cxx --target=aarch64-linux-gnu -std=c++26 -fsyntax-only %s
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -fsyntax-only %s
// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -fsyntax-only %s
// RUN: %cxx --target=x86_64-apple-macosx -std=c++26 -fsyntax-only %s
// RUN: %cxx --target=wasm32-wasip1 -std=c++26 -fsyntax-only %s
// RUN: %cxx --target=wasm32-unknown-emscripten -std=c++26 -fsyntax-only %s

static_assert(__is_same(__int64, long long));
static_assert(__is_same(signed __int64, long long));
static_assert(__is_same(unsigned __int64, unsigned long long));
static_assert(!__is_same(__int64, long));

int pick(long);
long pick(long long);
unsigned pick(unsigned long long);

template <class T, class Expected>
void conversions(T value) {
  static_assert(__is_same(decltype(pick(value)), Expected));
  static_assert(__is_same(decltype(value + 1L), T));
  T copy = 2L;
  long converted = copy;
}

template void conversions<__int64, long>(__int64);
template void conversions<unsigned __int64, unsigned>(unsigned __int64);
