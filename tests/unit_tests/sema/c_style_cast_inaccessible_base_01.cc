// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics
// [expr.cast]/4, [expr.type.conv]/1

struct Pad {
  int pad = 10;
};

struct Base {
  int b = 20;
  constexpr auto read() const -> int { return b; }
};

struct Priv : Pad, private Base {
  int d = 30;
  constexpr auto read_derived() const -> int { return d; }
};

struct Prot : Pad, protected Base {
  int p = 40;
};

struct Deep : protected Prot {
  int deep = 50;
};

struct ConvToPriv {
  Priv* ptr;
  constexpr operator Priv*() const { return ptr; }
  constexpr operator Priv&() const { return *ptr; }
};

constexpr auto test_pointer_and_ref_casts() -> bool {
  Priv priv;
  const Priv& cpriv = priv;

  Base* bp = (Base*)&priv;
  const Base* cbp = (const Base*)&priv;
  Base* bp_from_const = (Base*)&cpriv;
  if (bp->b != 20 || cbp->b != 20 || bp_from_const->b != 20) return false;

  Priv* dp = (Priv*)bp;
  const Priv* cdp = (const Priv*)bp;
  Priv* dp_from_const = (Priv*)cbp;
  if (dp->pad != 10 || dp->d != 30) return false;
  if (cdp->pad != 10 || cdp->d != 30) return false;
  if (dp_from_const->pad != 10 || dp_from_const->d != 30) return false;

  Base& br = (Base&)priv;
  const Base& cbr = (const Base&)priv;
  Base& br_from_const = (Base&)cpriv;
  Base&& brr = (Base&&)priv;
  if (br.b != 20 || cbr.b != 20 || br_from_const.b != 20 || brr.b != 20)
    return false;

  if (((const Base&)Priv{}).b != 20) return false;
  if (((Base&&)Priv{}).b != 20) return false;

  Priv& dr = (Priv&)br;
  const Priv& cdr = (const Priv&)br;
  Priv& dr_from_const = (Priv&)cbr;
  Priv&& drr = (Priv&&)br;
  if (dr.d != 30 || cdr.d != 30 || dr_from_const.d != 30 || drr.d != 30)
    return false;

  using BasePtr = Base*;
  using PrivPtr = Priv*;
  using BaseRef = Base&;
  using PrivRef = Priv&;
  if (BasePtr(&priv)->b != 20) return false;
  if (PrivPtr(bp)->d != 30) return false;
  if (BaseRef(priv).b != 20) return false;
  if (PrivRef(br).d != 30) return false;

  Deep deep;
  Base* deep_base = (Base*)&deep;
  Deep* deep_back = (Deep*)deep_base;
  if (deep_base->b != 20 || deep_back->deep != 50) return false;

  ConvToPriv conv{&priv};
  if (((Base*)conv)->b != 20) return false;
  if (((Base&)conv).b != 20) return false;

  return true;
}

static_assert(test_pointer_and_ref_casts());

constexpr auto test_member_pointer_casts() -> bool {
  Priv priv;
  Base& base = (Base&)priv;

  int Base::* pmb = &Base::b;
  int Priv::* pmd = (int Priv::*)pmb;
  int Base::* pmb_back = (int Base::*)pmd;
  if (priv.*pmd != 20 || base.*pmb_back != 20) return false;

  const int Base::* cpmb = &Base::b;
  int Priv::* pmd_from_const = (int Priv::*)cpmb;
  if (priv.*pmd_from_const != 20) return false;

  return true;
}

static_assert(test_member_pointer_casts());

auto test_runtime_casts(Priv& priv, const Priv& cpriv) -> int {
  Base& base = (Base&)priv;
  Base&& brr_from_const = (Base&&)cpriv;
  auto pmfb = &Base::read;
  auto pmfd = (int (Priv::*)() const)pmfb;
  auto pmfb_back = (int (Base::*)() const)pmfd;
  return brr_from_const.b + (priv.*pmfd)() + (base.*pmfb_back)();
}
