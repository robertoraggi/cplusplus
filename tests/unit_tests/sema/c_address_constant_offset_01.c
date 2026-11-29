// RUN: %cxx -std=c11 -verify -fsyntax-only %s

typedef __UINTPTR_TYPE__ uintptr_t;

struct Inner {
  int x;
  int y;
};

struct S {
  int a;
  double b;
  struct Inner in;
  int arr[4];
};

struct Entry {
  uintptr_t offset;
};

static const uintptr_t o1 = (uintptr_t)&((struct S*)0)->b;
static const uintptr_t o2 = (uintptr_t)((char*)&((struct S*)0)->b);
static const uintptr_t o3 = (uintptr_t)&((struct S*)0)->in.y;
static const uintptr_t o4 = (uintptr_t)&((struct S*)0)->arr[2];
static const uintptr_t o5 = (uintptr_t)((struct S*)0)->arr;
static const uintptr_t o6 = (uintptr_t)((char*)&((struct S*)0)->b - (char*)0);
static const uintptr_t o7 = (uintptr_t)&(((struct S*)0)[1].b);
static const uintptr_t o8 = (uintptr_t)&(*(struct S*)0).b;

static const struct Entry table[] = {
    {(uintptr_t)((char*)&((struct S*)0)->b)},
    {(uintptr_t)((char*)&((struct S*)0)->in.y)},
};

static const int bad_read = ((struct S*)0)->a;  // expected-error {{initializer for an object with static or thread storage duration must be constant}}
static const int bad_deref = *(&((struct S*)0)->a);  // expected-error {{initializer for an object with static or thread storage duration must be constant}}
