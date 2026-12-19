// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

void undeclared() {
  goto missing;  // expected-error {{use of undeclared label 'missing'}}
  void* p = &&absent;  // expected-error {{use of undeclared label 'absent'}}
  (void)p;
}

void beforeIntroduction() {
  goto later;
later:;
}

void lambdas() {
outer:;
  auto inner = [] {
    goto outer;  // expected-error {{use of undeclared label 'outer'}}
  };
  auto own = [] {
  outer:;
    goto outer;
  };
  (void)inner;
  (void)own;
}

void localClass() {
  struct S {
    void m() {
      goto label;  // expected-error {{use of undeclared label 'label'}}
    }
  };
label:;
}

void constexprIf() {
  if constexpr (true) {
  inside:;
  }
  goto inside;  // expected-error {{label 'inside' is declared in a control-flow-limited statement that does not enclose this goto statement}}
  if constexpr (true) {
    goto outside;
  } else {
    goto inside;  // expected-error {{label 'inside' is declared in a control-flow-limited statement that does not enclose this goto statement}}
  }
outside:;
  if constexpr (true) {
    if constexpr (true) {
      goto nested;
    }
  nested:;
  }
}

void constevalIf() {
  if consteval {
  immediate:;
  } else {
    goto immediate;  // expected-error {{label 'immediate' is declared in a control-flow-limited statement that does not enclose this goto statement}}
  }
}

void tryBlocks() {
  try {
  tried:;
    goto handled;  // expected-error {{label 'handled' is declared in a control-flow-limited statement that does not enclose this goto statement}}
  } catch (...) {
  handled:;
    goto tried;  // expected-error {{label 'tried' is declared in a control-flow-limited statement that does not enclose this goto statement}}
  }
  goto tried;  // expected-error {{label 'tried' is declared in a control-flow-limited statement that does not enclose this goto statement}}
  try {
    goto after;
  } catch (...) {
  }
after:;
}

void functionTryBlock() try {
body:;
} catch (...) {
  goto body;  // expected-error {{label 'body' is declared in a control-flow-limited statement that does not enclose this goto statement}}
}

int statementExpression() {
  int value = ({
  computed:;
    1;
  });
  goto computed;  // expected-error {{label 'computed' is declared in a control-flow-limited statement that does not enclose this goto statement}}
  return value;
}

void indirect() {
target:;
  void* p = &&target;
  goto *p;
}
