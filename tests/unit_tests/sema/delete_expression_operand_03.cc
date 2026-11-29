// RUN: %cxx -verify -fsyntax-only %s

struct Incomplete;

void incomplete(Incomplete* p) {
  delete p;    // expected-error {{object being deleted has incomplete class type 'Incomplete'}}
  delete[] p;  // expected-error {{object being deleted has incomplete class type 'Incomplete'}}
}

void unknownBound(int (*p)[]) {
  delete p;
  delete[] p;
}

template <class T>
struct Wrapper {
  T value;
};

void implicitInstantiation(Wrapper<int>* p) { delete p; }

struct Later;

template <class T>
void destroy(T* p) {
  delete p;
}

struct Later {};

template void destroy<Later>(Later*);

template <class T>
void destroyIncomplete(T* p) {
  delete p;  // expected-error {{object being deleted has incomplete class type 'Incomplete'}}
}

template void destroyIncomplete<Incomplete>(Incomplete*);  // expected-note {{in instantiation of function template specialization 'destroyIncomplete<Incomplete>' requested here}}

template <class T>
void destroyValue(T value) {
  delete value;  // expected-error {{operand of type 'int' is not a pointer to object type}}
}

template void destroyValue<int*>(int*);
template void destroyValue<int>(int);  // expected-note {{in instantiation of function template specialization 'destroyValue<int>' requested here}}
