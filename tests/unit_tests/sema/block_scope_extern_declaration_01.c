// RUN: %cxx --target=arm64-apple-macosx -verify -fsyntax-only %s
// RUN: %cxx --target=aarch64-linux-gnu -verify -fsyntax-only %s

// clang-format off

void declaresEnvironment(void) { extern char** environment; }
extern char** environment;
int readsEnvironment(void) { return environment != 0; }

void declaresCounter(void) { extern int counter; }
int counter = 1;
int readsCounter(void) { return counter; }

void declaresTable(void) { extern int table[]; }
extern int table[3];
_Static_assert(sizeof table == 3 * sizeof(int), "");

void declaresHidden(void) { extern int hidden; }
void redeclaresHidden(void) { extern int hidden; }
int readsHidden(void) { return hidden; }
// expected-error@-1 {{use of undeclared identifier 'hidden'}}
