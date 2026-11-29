// RUN: %cxx --target=x86_64-unknown-linux-gnu -O0 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-unknown-linux-gnu -O0 -emit-llvm %s -o - | %filecheck --check-prefix=GUARD %s
// RUN: %cxx --target=arm64-apple-darwin -O0 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=arm64-apple-darwin -O0 -emit-llvm %s -o - | %filecheck --check-prefix=GUARD %s
// RUN: %cxx --target=x86_64-unknown-linux-gnu -O2 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-unknown-linux-gnu -O2 -emit-llvm %s -o - | %filecheck --check-prefix=GUARD %s
// RUN: %cxx --target=x86_64-unknown-linux-gnu -O0 -fexperimental-cxxir -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-unknown-linux-gnu -O0 -fexperimental-cxxir -emit-llvm %s -o - | %filecheck --check-prefix=GUARD %s

// GUARD-NOT: call void @guarded
extern "C" void guarded();
extern "C" void taken(int);

constexpr bool disabled() { return false; }
constexpr bool evaluated() { return __builtin_is_constant_evaluated(); }
constexpr bool local_addresses() {
  int object = 0;
  int& reference = object;
  return &reference == &object;
}
constexpr bool consteval_branch() {
  if consteval {
    return true;
  } else {
    return false;
  }
}
constexpr bool negated_consteval_branch() {
  if !consteval {
    return false;
  } else {
    return true;
  }
}

extern "C" void ordinary() {
  if (disabled()) guarded();
  if (evaluated()) guarded();
  if (consteval_branch()) guarded();
  if (negated_consteval_branch()) guarded();
  if (!local_addresses()) guarded();
  if constexpr (!evaluated()) guarded();
  if constexpr (!consteval_branch()) guarded();
  if constexpr (!negated_consteval_branch()) guarded();
  if (true)
    taken(1);
  else
    guarded();
}

extern "C" void loops() {
  while (disabled()) guarded();
  for (; evaluated(); guarded()) guarded();
  do {
    taken(2);
  } while (consteval_branch());
}

extern "C" void switches() {
  switch (2) {
    case 1:
      guarded();
      break;
    case 2:
      taken(3);
      break;
    default:
      guarded();
  }
  switch (-3) {
    case -4 ... -2:
      taken(4);
      break;
    default:
      guarded();
  }
  switch (0xf000000000000001ULL) {
    case 0xf000000000000001ULL:
      taken(5);
      break;
    default:
      guarded();
  }
}

template <bool B>
void specialized() {
  if (B) guarded();
  while (B) guarded();
  for (; B; guarded()) guarded();
}

extern "C" void instantiated() { specialized<false>(); }

// CHECK-DAG: define {{.*}}void @ordinary(
// CHECK-DAG: define {{.*}}void @loops(
// CHECK-DAG: define {{.*}}void @switches(
// CHECK-DAG: define {{.*}}void @instantiated(
