// RUN: %cxx -verify -fsyntax-only %s

// expected-no-diagnostics

template <class T> char ptr(T*);
template <class T> int ptr(...);
static_assert(sizeof(ptr<int&>(0)) == sizeof(int));
template <class T> char arr(T(*)[2]);
template <class T> int arr(...);
static_assert(sizeof(arr<int&>(0)) == sizeof(int));
static_assert(sizeof(arr<void>(0)) == sizeof(int));
static_assert(sizeof(arr<int()>(0)) == sizeof(int));
static_assert(sizeof(arr<int>(0)) == sizeof(char));
template <class T> char ret(T(*)());
template <class T> int ret(...);
static_assert(sizeof(ret<int[2]>(0)) == sizeof(int));
static_assert(sizeof(ret<int()>(0)) == sizeof(int));
template <class T> char ref(T&);
template <class T> int ref(...);
static_assert(sizeof(ref<void>(0)) == sizeof(int));
struct S {};
template <class T> char mp(T S::*);
template <class T> int mp(...);
static_assert(sizeof(mp<int&>(0)) == sizeof(int));
static_assert(sizeof(mp<void>(0)) == sizeof(int));
static_assert(sizeof(mp<int>(0)) == sizeof(char));
template <class T> char pm(int T::*);
template <class T> int pm(...);
static_assert(sizeof(pm<int>(0)) == sizeof(int));
