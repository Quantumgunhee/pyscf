/* Finite-temperature coupled-cluster kernels: Volterra (imaginary-time) quadrature with exponential factors.
 *
 * Based on the quadrature scheme of kelvin (A. F. White and G. K.-L. Chan, JCTC 14, 5690 (2018);
 * JCP 152, 224104 (2020)), re-implemented in C with OpenMP to avoid the O(ng * n) temporaries of the
 * vectorized Python version.
 *
 * Layout: arrays on the time grid are row-major [ng][n] (n = number of amplitude elements, contiguous).
 *
 *   forward  out[y,k] = sum_{x<=y} G[y,x] exp((t[x] - t[y]) D[k]) R[x,k]
 *   adjoint  out[s,k] = sum_{y>=s} g[y] G[y,s] exp((t[s] - t[y]) D[k]) L[y,k] / g[s]
 *
 * With uniform = 1 the grid spacing is constant and exp((t[x]-t[y]) D) = f^(y-x), f = exp(-dt D),
 * accumulated by recurrence (one exp per element); otherwise the factors are evaluated directly.
 */
#include <stdlib.h>
#include <math.h>
#include "config.h"

void FTCCvolterra_forward(double *out, const double *R, const double *G, const double *t,
                          const double *D, int ng, size_t n, int uniform)
{
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < n; k++) {
                const double d = D[k];
                if (uniform && ng > 1) {
                        const double f = exp(-(t[1] - t[0]) * d);
                        for (int y = 0; y < ng; y++) {
                                double acc = 0.0, w = 1.0;
                                for (int x = y; x >= 0; x--) {
                                        acc += G[(size_t)y * ng + x] * w * R[(size_t)x * n + k];
                                        w *= f;
                                }
                                out[(size_t)y * n + k] = acc;
                        }
                } else {
                        for (int y = 0; y < ng; y++) {
                                double acc = 0.0;
                                for (int x = 0; x <= y; x++) {
                                        acc += G[(size_t)y * ng + x] * exp((t[x] - t[y]) * d) * R[(size_t)x * n + k];
                                }
                                out[(size_t)y * n + k] = acc;
                        }
                }
        }
}

void FTCCvolterra_adjoint(double *out, const double *L, const double *G, const double *g, const double *t,
                          const double *D, int ng, size_t n, int uniform)
{
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < n; k++) {
                const double d = D[k];
                if (uniform && ng > 1) {
                        const double f = exp(-(t[1] - t[0]) * d);
                        for (int s = 0; s < ng; s++) {
                                double acc = 0.0, w = 1.0;
                                for (int y = s; y < ng; y++) {
                                        acc += g[y] * G[(size_t)y * ng + s] * w * L[(size_t)y * n + k];
                                        w *= f;
                                }
                                out[(size_t)s * n + k] = (g[s] != 0.0) ? acc / g[s] : 0.0;
                        }
                } else {
                        for (int s = 0; s < ng; s++) {
                                double acc = 0.0;
                                for (int y = s; y < ng; y++) {
                                        acc += g[y] * G[(size_t)y * ng + s] * exp((t[s] - t[y]) * d) * L[(size_t)y * n + k];
                                }
                                out[(size_t)s * n + k] = (g[s] != 0.0) ? acc / g[s] : 0.0;
                        }
                }
        }
}
