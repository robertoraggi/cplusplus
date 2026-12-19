// RUN: %cxx --target=arm64-apple-macosx -verify -fsyntax-only %s
// RUN: %cxx --target=aarch64-linux-gnu -verify -fsyntax-only %s

// clang-format off

void declaresEnvironment() { extern char** environment; }
extern char** environment;
auto readsEnvironment() -> bool { return environment != nullptr; }

void declaresCounter() { extern int counter; }
int counter = 1;
auto readsCounter() -> int { return counter; }

void declaresTotal() { extern int total; }
extern int total;
auto readsTotalInBlock() -> int { extern int total; return total; }
auto readsTotal() -> int { return total + readsTotalInBlock(); }

void declaresTable() { extern int table[]; }
extern int table[3];
static_assert(sizeof table == 3 * sizeof(int));

namespace N {
void declaresMember() { extern int member; }
}
namespace N {
extern int member;
}
auto readsMember() -> int { return N::member; }

void declaresHidden() { extern int hidden; }
void redeclaresHidden() { extern int hidden; }
auto readsHidden() -> int { return hidden; }
// expected-error@-1 {{use of undeclared identifier 'hidden'}}

void declaresUnseen() { extern int unseen; }
auto readsUnseen() -> int { return unseen; }
// expected-error@-1 {{use of undeclared identifier 'unseen'}}
