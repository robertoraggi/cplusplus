// RUN: %cxx -verify -fsyntax-only %s
// [expr.cast]/4

struct Base {
  int b = 1;
  void f();
};

struct Pub : Base {};
struct Priv : private Base {
  int d = 2;
  void df();
};

struct Virt : virtual Base {
  int v = 3;
  void vf();
};

struct Left : private Base {};
struct Right : private Base {};
struct Amb : Left, Right {
  int a = 4;
  void af();
};

struct TakesBasePtr {
  TakesBasePtr(Base*);
};

struct TakesBaseRef {
  TakesBaseRef(const Base&);
};

void test_ambiguous(Amb* ap, const Amb* cap, Amb& ar, Base* bp, const Base* cbp,
                    Base& br) {
  // expected-error@+1 {{'Base' is an ambiguous base class of 'Amb'}}
  (void)(Base*)ap;
  // expected-error@+1 {{'Base' is an ambiguous base class of 'Amb'}}
  (void)(Base*)cap;
  // expected-error@+1 {{'Base' is an ambiguous base class of 'Amb'}}
  (void)(Base&)ar;
  // expected-error@+1 {{'Base' is an ambiguous base class of 'Amb'}}
  (void)(const Base&)Amb{};
  // expected-error@+1 {{'Base' is an ambiguous base class of 'Amb'}}
  (void)(Amb*)bp;
  // expected-error@+1 {{'Base' is an ambiguous base class of 'Amb'}}
  (void)(Amb*)cbp;
  // expected-error@+1 {{'Base' is an ambiguous base class of 'Amb'}}
  (void)(Amb&)br;
}

void test_virtual(Base* bp, const Base* cbp, Base& br) {
  // expected-error@+1 {{'Base' is a virtual base class of 'Virt'}}
  (void)(Virt*)bp;
  // expected-error@+1 {{'Base' is a virtual base class of 'Virt'}}
  (void)(Virt*)cbp;
  // expected-error@+1 {{'Base' is a virtual base class of 'Virt'}}
  (void)(Virt&)br;
}

void test_member_pointers(int Base::* pmb, int Virt::* pmv, int Amb::* pma,
                          int Priv::* pmd, void (Base::*pmfb)(),
                          void (Virt::*pmfv)()) {
  // expected-error@+1 {{'Base' is a virtual base class of 'Virt'}}
  (void)(int Virt::*)pmb;
  // expected-error@+1 {{'Base' is a virtual base class of 'Virt'}}
  (void)(int Base::*)pmv;
  // expected-error@+1 {{'Base' is a virtual base class of 'Virt'}}
  (void)(void (Virt::*)())pmfb;
  // expected-error@+1 {{'Base' is a virtual base class of 'Virt'}}
  (void)(void (Base::*)())pmfv;
  // expected-error@+1 {{'Base' is an ambiguous base class of 'Amb'}}
  (void)(int Amb::*)pmb;
  // expected-error@+1 {{'Base' is an ambiguous base class of 'Amb'}}
  (void)(int Base::*)pma;
  // expected-error@+1 {{'Base' is an inaccessible base class of 'Priv'}}
  (void)static_cast<int Priv::*>(pmb);
  // expected-error@+1 {{'Base' is an inaccessible base class of 'Priv'}}
  (void)static_cast<int Base::*>(pmd);
}

void test_non_pointer_targets_and_static_cast(Priv* dp, Priv& dr) {
  // expected-error@+1 {{'Base' is an inaccessible base class of 'Priv'}}
  (void)(TakesBasePtr)dp;
  // expected-error@+1 {{'Base' is an inaccessible base class of 'Priv'}}
  (void)(TakesBaseRef)dr;
  // expected-error@+1 {{'Base' is an inaccessible base class of 'Priv'}}
  (void)(Base)dr;
  // expected-error@+1 {{invalid C-style cast of 'Priv' to 'Base'}}
  (void)(Base&)Priv{};
  // expected-error@+1 {{invalid C-style cast of 'Pub' to 'Base'}}
  (void)(Base&)Pub{};
  // expected-error@+1 {{'Base' is an inaccessible base class of 'Priv'}}
  (void)static_cast<const Base&>(Priv{});
}
