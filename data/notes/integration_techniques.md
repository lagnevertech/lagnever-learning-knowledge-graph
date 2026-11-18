# Integration techniques

An indefinite integral is a family of antiderivatives, so every answer carries a constant of integration, + C. Leaving it out costs marks.

Substitution works when the derivative of an inner function appears as a factor. In the integral of 2x cos(x^2), put u = x^2, so du = 2x dx and the integral becomes the integral of cos u, which is sin(x^2) + C. In a definite integral, change the limits along with the variable, or substitute back before using the original limits. Keeping the old x-limits after substituting is a common mistake.

Integration by parts, the integral of u dv = uv - the integral of v du, needs a sensible choice of u. The ILATE order (inverse trigonometric, logarithmic, algebraic, trigonometric, exponential) usually works: for x e^x choose u = x. Rational functions are first split with partial fractions, which needs confident factorising of the denominator.

Linear differential equations dy/dx + Py = Q are solved by multiplying through by the integrating factor e^(integral of P dx), which often needs integration by parts at the end.
