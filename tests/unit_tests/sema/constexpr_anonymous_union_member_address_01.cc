// RUN: %cxx -verify -fcheck -std=c++26 %s

// expected-no-diagnostics

struct InlineBuffer {
  char* data;
  union {
    char local[16];
    unsigned long capacity;
  };

  constexpr InlineBuffer(const char* text) : data(local) {
    for (int i = 0; i < 16; ++i) local[i] = char();
    for (int i = 0; text[i]; ++i) local[i] = text[i];
  }

  constexpr ~InlineBuffer() {
    if (data != local) delete[] data;
  }

  constexpr bool is_local() const { return data == local; }
};

consteval bool destroyed_with_same_address() {
  InlineBuffer buffer = "x";
  return buffer.is_local() && buffer.data[0] == 'x';
}

static_assert(destroyed_with_same_address());

struct NestedBuffer {
  int* data;
  struct {
    union {
      int local[2];
      long capacity;
    };
  };

  constexpr NestedBuffer() : data(local) { local[0] = 1; }

  constexpr ~NestedBuffer() {
    if (data != local) throw 1;
  }
};

consteval int nested() {
  NestedBuffer buffer;
  return buffer.data[0];
}

static_assert(nested() == 1);
