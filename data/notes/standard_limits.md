# Standard trigonometric limits

Two limits carry most of the trigonometry in this chapter: sin x / x tends to 1 and (1 - cos x)/x^2 tends to 1/2 as x tends to 0. Both are true only when x is measured in radians; in degrees the first limit would be pi/180.

The cosine limit trips students up. Many guess that (1 - cos x)/x^2 also tends to 1. Rewrite the numerator with the half-angle identity, 1 - cos x = 2 sin^2(x/2). Then (1 - cos x)/x^2 = (1/2) (sin(x/2)/(x/2))^2, which tends to 1/2.

When the angle inside the sine does not match the denominator, adjust it. For sin x / (2x), the limit is 1/2, not 1. For sin 5x / sin 3x, divide top and bottom by x to get 5/3. The habit to build is to make the denominator match the argument of the sine before using the standard result.

A 0/0 form is a signal to simplify, not a final answer. For algebraic limits like (x^2 - 4)/(x - 2) as x tends to 2, factorise and cancel to get 4. The power result (x^n - a^n)/(x - a) tending to n a^(n-1) saves time in JEE.
