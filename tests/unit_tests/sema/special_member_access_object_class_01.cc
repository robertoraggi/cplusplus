// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

struct Base {
 protected:
  Base();
  Base(int);
  Base(const Base&);
  Base& operator=(const Base&);
  ~Base();
};

struct Derived : Base {
  Derived() : Base(1) {}
  Derived(int) : Base{1} {}
  Derived(char) {}
  Derived(const Derived& other) : Base(other) {}
  Derived& operator=(const Derived&) = default;

  static void variable() {
    // expected-error@1 {{calling a protected destructor of class 'Base'}}
    Base base(1);  // expected-error {{calling a protected constructor of class 'Base'}}
  }
  static void allocated() {
    new Base(1);  // expected-error {{calling a protected constructor of class 'Base'}}
  }
  static void deleted(Base* base) {
    delete base;  // expected-error {{calling a protected destructor of class 'Base'}}
  }
  static void derived() { Derived d(1); }
};

struct VirtualDerived : virtual Base {
  VirtualDerived() : Base(1) {}
};

struct MostDerived : VirtualDerived {
  MostDerived() : Base(1) {}
};

struct Aggregate : Base {
  static void inside() {
    // expected-error@1 {{calling a protected destructor of class 'Base'}}
    Aggregate aggregate{{1}};  // expected-error {{calling a protected constructor of class 'Base'}}
  }
};

struct ImplicitMember : Base {
  Base member;
};

static_assert(!__is_constructible(ImplicitMember));
static_assert(!__is_constructible(ImplicitMember, const ImplicitMember&));

ImplicitMember implicitMember;  // expected-error {{call to implicitly-deleted default constructor of 'ImplicitMember'}}

struct ImplicitBase : Base {};

static_assert(__is_constructible(ImplicitBase));
static_assert(__is_constructible(ImplicitBase, const ImplicitBase&));
static_assert(__is_assignable(ImplicitBase&, const ImplicitBase&));

ImplicitBase implicitBase;

struct Converting {
  Converting(const Converting&);

 protected:
  Converting(int);
};

void take(Converting);

struct DerivedConverting : Converting {
  DerivedConverting();

  static void convert() {
    take(1);  // expected-error {{calling a protected constructor of class 'Converting'}}
    Converting copy = 1;  // expected-error {{calling a protected constructor of class 'Converting'}}
    const Converting& reference = 1;  // expected-error {{calling a protected constructor of class 'Converting'}}
  }
};

struct PrivateConverting {
 private:
  PrivateConverting(int);
  friend void befriended();
};

void takePrivate(PrivateConverting);

void befriended() { takePrivate(1); }

void unrelated() {
  takePrivate(1);  // expected-error {{calling a private constructor of class 'PrivateConverting'}}
}
