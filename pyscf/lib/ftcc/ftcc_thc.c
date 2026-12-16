/* Exact THC spin-pair kernel, real float64. All arrays are C contiguous.
 * Projection costs one pass over the dense t2. tv[p,a,i,j], to[q,a,b,i]
 * have only three orbital axes. */
#include <stddef.h>

void FTCCthc_project(int n, const double *restrict t2, const double *restrict v,
             const double *restrict o, double *restrict tv, double *restrict to)
{
    const size_t nn = (size_t)n*n, cube = nn*n;
    for (int a=0; a<n; ++a) {
        double *x = tv + a*nn, *y = x + cube;
        for (int b=0; b<n; ++b) {
            size_t ab = (size_t)a*n+b;
            for (int i=0; i<n; ++i) {
                const double *t = t2 + ab*nn + i*n;
                double s=0., r=0.;
                #pragma omp simd reduction(+:s,r)
                for (int j=0; j<n; ++j) {
                    double z = t[j];
                    x[i*n+j] += z*v[b];
                    y[i*n+j] += z*v[b+n];
                    s += z*o[j];
                    r += z*o[j+n];
                }
                to[ab*n+i] = s;
                to[ab*n+i+cube] = r;
            }
        }
    }
}

/* L[k,a,i] R[k,b,j] is the unpermuted ring. Fuse ladders, Fock and
 * rings, visiting only a<b and i<j. Accumulate the signed residual.
 * Reflect to the other three quadrants once after all spin pairs. */
void FTCCthc_accumulate(int n, double *restrict out, const double *restrict tv,
                const double *restrict to, const double *restrict vv,
                const double *restrict oo, const double *restrict left,
                const double *restrict right, const double *restrict l,
                const double *restrict r)
{
    const size_t nn = (size_t)n*n, cube = nn*n;
    for (int a=0; a<n; ++a) {
        for (int b=a+1; b<n; ++b) {
            size_t ab = (size_t)a*n+b;
            for (int i=0; i<n; ++i) {
                size_t ai = (size_t)a*n+i, bi = (size_t)b*n+i;
                #pragma omp simd
                for (int j=i+1; j<n; ++j) {
                    size_t aj = (size_t)a*n+j, bj = (size_t)b*n+j, ij = (size_t)i*n+j;
                    double z = left[ab]*right[ij];
                    for (int p=0; p<2; ++p) {
                        z += vv[p*n+b]*tv[p*cube+a*nn+ij] - vv[p*n+a]*tv[p*cube+b*nn+ij];
                        z += oo[p*n+i]*to[p*cube+ab*n+j] - oo[p*n+j]*to[p*cube+ab*n+i];
                    }
                    for (int k=0; k<4; ++k) {
                        const double *x = l+k*nn, *y = r+k*nn;
                        z += x[ai]*y[bj] - x[bi]*y[aj] - x[aj]*y[bi] + x[bj]*y[ai];
                    }
                    out[ab*nn+ij] -= z;
                }
            }
        }
    }
}

void FTCCthc_reflect(int n, double *out)
{
    const size_t nn = (size_t)n*n;
    for (int a=0; a<n; ++a)
        for (int b=a+1; b<n; ++b) {
            double *ab = out + (a*n+b)*nn, *ba = out + (b*n+a)*nn;
            for (int i=0; i<n; ++i)
                for (int j=i+1; j<n; ++j) {
                    double z = ab[i*n+j];
                    ab[j*n+i] = ba[i*n+j] = -z;
                    ba[j*n+i] = z;
                }
        }
}
