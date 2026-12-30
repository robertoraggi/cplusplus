// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct Point {
  int x;
  int y;
};

struct References {
  const Point& point;
  const int& number;
};

constexpr int sum(References references) {
  return references.point.x + references.point.y + references.number;
}

constexpr int locals() {
  References direct{Point{1, 2}, 3};
  References nested{{4, 5}, {6}};
  return sum(direct) + sum(nested);
}

static_assert(sum({{1, 2}, 3}) == 6);
static_assert(sum(References(Point{1, 2}, 3)) == 6);
static_assert(locals() == 21);

struct Mutable {
  int& number;
};

struct Narrow {
  const char& character;
};

void rejected(int value) {
  Mutable valid{value};
  // expected-error@1 {{cannot initialize member 'number' of type 'int&' with expression of type 'int'}}
  Mutable temporary{1};
  // expected-error@1 {{narrowing conversion from 'int' to 'const char&' in braced-init-list}}
  Narrow narrow{value};
}
