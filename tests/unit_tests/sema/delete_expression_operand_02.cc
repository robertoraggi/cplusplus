// RUN: %cxx -verify -fsyntax-only %s

struct S {
  int x;
};

using Function = void (*)();

struct ToPointer {
  operator S*();
};

struct ToTwoPointers {
  operator S*();
  operator int*();
};

struct ToPointerAndConst {
  operator S*();
  operator const S*();
};

struct ToPointerAndConstPointer {
  operator S*();
  operator S* const();
};

struct ToPointerAndReference {
  operator S*();
  operator S*&();
};

struct ToInt {
  operator int();
};

struct ToVoidPointer {
  operator void*();
};

struct ToFunctionPointer {
  operator Function();
};

struct ExplicitPointer {
  explicit operator S*();
};

struct TemplatePointer {
  template <class T>
  operator T*();
};

struct PointerAndTemplate {
  operator S*();
  template <class T>
  operator T*();
};

struct PointerAndVoidPointer {
  operator S*();
  operator void*();
};

struct CvOverloads {
  operator S*() const;
  operator S*();
};

struct RefQualified {
  operator S*() &;
  operator S*() &&;
};

struct Base {
  operator int();
};

struct Derived : Base {
  operator S*();
};

void accepted(ToPointer a, PointerAndTemplate b, PointerAndVoidPointer c,
              CvOverloads d, const CvOverloads e, RefQualified f, Derived g) {
  delete a;
  delete b;
  delete c;
  delete d;
  delete e;
  delete f;
  delete RefQualified{};
  delete g;
}

void rejected(ToTwoPointers a, ToPointerAndConst b, ToPointerAndConstPointer c,
              ToPointerAndReference d, ToInt e, ToVoidPointer f,
              ToFunctionPointer g, ExplicitPointer h, TemplatePointer i, S j) {
  delete a;  // expected-error {{cannot contextually implicitly convert 'ToTwoPointers' to a pointer to object type}}
  delete b;  // expected-error {{cannot contextually implicitly convert 'ToPointerAndConst' to a pointer to object type}}
  delete c;  // expected-error {{cannot contextually implicitly convert 'ToPointerAndConstPointer' to a pointer to object type}}
  delete d;  // expected-error {{cannot contextually implicitly convert 'ToPointerAndReference' to a pointer to object type}}
  delete e;  // expected-error {{cannot contextually implicitly convert 'ToInt' to a pointer to object type}}
  delete f;  // expected-error {{cannot contextually implicitly convert 'ToVoidPointer' to a pointer to object type}}
  delete g;  // expected-error {{cannot contextually implicitly convert 'ToFunctionPointer' to a pointer to object type}}
  delete h;  // expected-error {{cannot contextually implicitly convert 'ExplicitPointer' to a pointer to object type}}
  delete i;  // expected-error {{cannot contextually implicitly convert 'TemplatePointer' to a pointer to object type}}
  delete j;  // expected-error {{cannot contextually implicitly convert 'S' to a pointer to object type}}
}
