// RUN: %cxx --target=x86_64-linux-gnu -O0 -emit-llvm %s -o - | %filecheck %s

template <class T>
struct Reader {
  int read(T c) const;
};

template <class T>
int Reader<T>::read(T c) const {
  if constexpr (sizeof(T) > 1) return Reader<char>{}.read(static_cast<char>(c));
  return c - '0';
}

template <class R>
int parse(R reader, char c) {
  return reader.read(c);
}

int consume(char c) { return parse(Reader<char>{}, c); }

// CHECK-DAG: call i32 @_ZNK6ReaderIcE4readEc(
// CHECK-DAG: define {{.*}}i32 @_ZNK6ReaderIcE4readEc(
