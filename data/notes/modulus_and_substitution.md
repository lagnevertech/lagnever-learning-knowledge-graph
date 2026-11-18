# Modulus equations and substitution

The modulus of a number is its distance from zero on the number line, so it can never be negative. That single idea settles most modulus questions. When a student meets |x| = 5, the distance from zero is 5, and there are two points at that distance: 5 and -5. The most common slip in class is to write only x = 5. When the right-hand side is negative, as in |2x + 1| = -4, there is no solution at all, because no distance is negative.

Many JEE questions hide a quadratic behind a modulus. In x^2 - 5|x| + 6 = 0, notice that x^2 = |x|^2, so putting t = |x| turns the equation into t^2 - 5t + 6 = 0. Solving gives t = 2 or t = 3. Students often stop here and report two solutions. The substitution is not finished until every value of t is mapped back: |x| = 2 gives x = ±2 and |x| = 3 gives x = ±3, so there are four real solutions.

The constraint on the new variable matters too. Because t = |x|, any negative value of t must be rejected before mapping back. In x^2 + 3|x| + 2 = 0 the roots for t are -1 and -2, both negative, so the equation has no real roots. The same check applies to t = x^2 in biquadratic equations such as x^4 - 5x^2 + 4 = 0.

A good routine to say out loud: substitute, solve for t, keep only t >= 0, then map each t back to x.
