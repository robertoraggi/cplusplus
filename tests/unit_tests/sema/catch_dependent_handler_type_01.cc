// RUN: %cxx -std=c++26 -fsyntax-only %s

template <class T>
struct failure {};

template <class T>
struct late;

template <class T>
int handle() {
  try {
    throw failure<T>{};
  } catch (failure<T> const&) {
  }
  try {
    throw late<T>{};
  } catch (late<T> const&) {
    return 0;
  }
  return 1;
}

template <class T>
struct late {};

int main() { return handle<int>(); }
