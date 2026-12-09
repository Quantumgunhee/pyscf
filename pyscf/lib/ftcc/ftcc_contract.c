/* Contraction helpers for the grid-batched FT-CC kernels (pyscf.ftcc._batch).
 *
 * FTCCbatch_dgemm   C[b] = alpha op(A[b]) op(B[b]) + beta C[b] over a stack of nb matrices (row-major), OpenMP
 *                   over the stack, one BLAS call per thread. A zero stride broadcasts an operand.
 * FTCCpermute_add   out = beta out + alpha in, with `in` read through arbitrary element strides (a transposed,
 *                   broadcast or sliced view); out is C-contiguous. Used for the operand transposes ahead of a
 *                   GEMM (beta = 0) and to accumulate a contraction result into a permuted target (beta = 1).
 */
#include <stdlib.h>
#include <stddef.h>
#include <string.h>

void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda, const double *b, const int *ldb,
            const double *beta, double *c, const int *ldc);
/* OpenBLAS thread control, if the linked BLAS is OpenBLAS */
extern int openblas_get_num_threads(void) __attribute__((weak));
extern void openblas_set_num_threads(int) __attribute__((weak));

/* row-major C(m,n) = alpha op(A) op(B) + beta C; ta = 'N': A is (m,k), 'T': A is (k,m); likewise B (k,n)/(n,k). */
static void rowmajor_dgemm(char ta, char tb, int m, int n, int k, double alpha, const double *A,
                           const double *B, double beta, double *C)
{
        /* column-major view: C^T(n,m) = op(B)^T op(A)^T */
        int lda = (ta == 'N') ? k : m;
        int ldb = (tb == 'N') ? n : k;
        int ldc = n;
        dgemm_(&tb, &ta, &n, &m, &k, &alpha, B, &ldb, A, &lda, &beta, C, &ldc);
}

void FTCCbatch_dgemm(int nb, char ta, char tb, int m, int n, int k, double alpha,
                     const double *A, size_t sa, const double *B, size_t sb, double beta, double *C, size_t sc)
{
        if (m == 0 || n == 0) {
                return;
        }
        if (nb == 1) {
                rowmajor_dgemm(ta, tb, m, n, k, alpha, A, B, beta, C);
                return;
        }
        /* one BLAS thread per node: a threaded (pthreads) OpenBLAS inside the OpenMP region oversubscribes */
        int nblas = openblas_get_num_threads ? openblas_get_num_threads() : 0;
        if (nblas > 1) openblas_set_num_threads(1);
#pragma omp parallel for schedule(static)
        for (int b = 0; b < nb; b++) {
                rowmajor_dgemm(ta, tb, m, n, k, alpha, A + b*sa, B + b*sb, beta, C + b*sc);
        }
        if (nblas > 1) openblas_set_num_threads(nblas);
}

#define MAXDIM 16

static inline void axpby(double *dst, double src, double alpha, double beta)
{
        *dst = (beta == 0 ? 0 : beta*(*dst)) + alpha*src;
}

#define TILE 32

void FTCCpermute_add(double *out, const double *in, const int *shape, const long *strides, int ndim,
                     double alpha, double beta)
{
        if (ndim == 0) {
                axpby(out, in[0], alpha, beta);
                return;
        }
        int d, last = ndim - 1;
        size_t total = 1;
        long ostr[MAXDIM];
        for (d = last; d >= 0; d--) {
                ostr[d] = total;
                total *= shape[d];
        }
        if (total == 0) {
                return;
        }
        /* axis along which the input is (closest to) contiguous */
        int p = last;
        for (d = 0; d < ndim; d++) {
                if (shape[d] > 1 && strides[d] != 0 &&
                    (labs(strides[d]) < labs(strides[p]) || shape[p] == 1 || strides[p] == 0)) {
                        p = d;
                }
        }
        if (p == last || labs(strides[last]) <= 1) {
                /* rows of out read with a single stride */
                const size_t ninner = shape[last];
                const size_t nouter = total / ninner;
                const long sl = strides[last];
#pragma omp parallel for schedule(static)
                for (size_t o = 0; o < nouter; o++) {
                        size_t r = o;
                        long off = 0;
                        for (int e = last - 1; e >= 0; e--) {
                                off += (long)(r % shape[e]) * strides[e];
                                r /= shape[e];
                        }
                        const double *src = in + off;
                        double *dst = out + o*ninner;
                        size_t j;
                        if (beta == 0) {
                                for (j = 0; j < ninner; j++) dst[j] = alpha*src[j*sl];
                        } else if (beta == 1) {
                                for (j = 0; j < ninner; j++) dst[j] += alpha*src[j*sl];
                        } else {
                                for (j = 0; j < ninner; j++) dst[j] = beta*dst[j] + alpha*src[j*sl];
                        }
                }
                return;
        }
        /* tiled 2D transpose between axis p (contiguous in `in`) and the last axis (contiguous in `out`),
         * looped over all remaining axes */
        const int np = shape[p], nl = shape[last];
        const long sp = strides[p], sl = strides[last], op = ostr[p];
        const size_t nrest = total / ((size_t)np * nl);
        const int tp = (np + TILE - 1) / TILE, tl = (nl + TILE - 1) / TILE;
        const size_t ntask = nrest * tp * tl;
#pragma omp parallel for schedule(static)
        for (size_t task = 0; task < ntask; task++) {
                size_t r = task / ((size_t)tp * tl);
                int bt = task % ((size_t)tp * tl);
                int ip0 = (bt / tl) * TILE, il0 = (bt % tl) * TILE;
                int ip1 = ip0 + TILE < np ? ip0 + TILE : np;
                int il1 = il0 + TILE < nl ? il0 + TILE : nl;
                long ioff = 0, ooff = 0;
                for (int e = last - 1; e >= 0; e--) {
                        if (e == p) continue;
                        long ie = r % shape[e];
                        r /= shape[e];
                        ioff += ie * strides[e];
                        ooff += ie * ostr[e];
                }
                for (int il = il0; il < il1; il++) {
                        const double *src = in + ioff + il*sl;
                        double *dst = out + ooff + il;
                        if (beta == 0) {
                                for (int ip = ip0; ip < ip1; ip++) dst[ip*op] = alpha*src[ip*sp];
                        } else if (beta == 1) {
                                for (int ip = ip0; ip < ip1; ip++) dst[ip*op] += alpha*src[ip*sp];
                        } else {
                                for (int ip = ip0; ip < ip1; ip++) dst[ip*op] = beta*dst[ip*op] + alpha*src[ip*sp];
                        }
                }
        }
}

/* Pair packing of X[b, p, q, r, s] (b < nb, all indices < m), invariant under (p<->q, r<->s):
 *   symmetric pair basis P+ : (p,p) -> p;  (p<q) -> m + tri(p,q), vector (e_pq + e_qp)/sqrt2
 *   antisymmetric basis  P- : (p<q) -> tri(p,q),                   vector (e_pq - e_qp)/sqrt2
 * with tri(p,q) the row-major index of p<q in the strict upper triangle. pp[b] = U+^T X U+, mm[b] = U-^T X U-. */
static inline size_t tri(int p, int q, int m)
{
        return (size_t)p*m - (size_t)p*(p + 1)/2 + (q - p - 1);
}

void FTCCpair_pack(double *pp, double *mm, const double *X, int nb, int m)
{
        const size_t m2 = (size_t)m*m, m4 = m2*m2;
        const size_t np = (size_t)m*(m + 1)/2, nm = (size_t)m*(m - 1)/2;
        const double h = 0.5, s = 0.70710678118654752440;
#pragma omp parallel for schedule(static) collapse(2)
        for (int b = 0; b < nb; b++) {
        for (int p = 0; p < m; p++) {
                const double *x = X + b*m4;
                double *ppb = pp + b*np*np, *mmb = mm + b*nm*nm;
                for (int q = p; q < m; q++) {
                        const double *xpq = x + ((size_t)p*m + q)*m2, *xqp = x + ((size_t)q*m + p)*m2;
                        const size_t Pp = (p == q) ? p : m + tri(p, q, m);
                        for (int r = 0; r < m; r++) {
                                for (int t = r; t < m; t++) {
                                        const size_t Sp = (r == t) ? r : m + tri(r, t, m);
                                        const size_t rt = (size_t)r*m + t, tr_ = (size_t)t*m + r;
                                        double v;
                                        if (p == q && r == t) {
                                                v = xpq[rt];
                                        } else if (p == q) {
                                                v = s*(xpq[rt] + xpq[tr_]);
                                        } else if (r == t) {
                                                v = s*(xpq[rt] + xqp[rt]);
                                        } else {
                                                v = h*(xpq[rt] + xpq[tr_] + xqp[rt] + xqp[tr_]);
                                                mmb[tri(p, q, m)*nm + tri(r, t, m)] =
                                                        h*(xpq[rt] - xpq[tr_] - xqp[rt] + xqp[tr_]);
                                        }
                                        ppb[Pp*np + Sp] = v;
                                }
                        }
                }
        }
        }
}

/* out[b, p, q, r, s] += alpha (U+ pp U+^T + U- mm U-^T)[pq, rs] */
void FTCCpair_unpack_add(double *out, const double *pp, const double *mm, int nb, int m, double alpha)
{
        const size_t m2 = (size_t)m*m, m4 = m2*m2;
        const size_t np = (size_t)m*(m + 1)/2, nm = (size_t)m*(m - 1)/2;
        const double s = 0.70710678118654752440;
#pragma omp parallel for schedule(static) collapse(3)
        for (int b = 0; b < nb; b++) {
        for (int p = 0; p < m; p++) {
        for (int q = 0; q < m; q++) {
                const double *ppb = pp + b*np*np, *mmb = mm + b*nm*nm;
                double *o = out + b*m4 + ((size_t)p*m + q)*m2;
                const size_t Pp = (p == q) ? p : m + tri(p < q ? p : q, p < q ? q : p, m);
                const double wp = (p == q) ? 1.0 : s;
                const double wm = (p == q) ? 0.0 : (p < q ? s : -s);
                const size_t Pm = (p == q) ? 0 : tri(p < q ? p : q, p < q ? q : p, m);
                const double *rowp = ppb + Pp*np, *rowm = mmb + Pm*nm;
                for (int r = 0; r < m; r++) {
                        for (int t = 0; t < m; t++) {
                                double v;
                                if (r == t) {
                                        v = wp*rowp[r];
                                } else {
                                        const int lo = r < t ? r : t, hi = r < t ? t : r;
                                        const size_t k = tri(lo, hi, m);
                                        v = wp*s*rowp[m + k];
                                        if (wm != 0) v += wm*(r < t ? s : -s)*rowm[k];
                                }
                                o[(size_t)r*m + t] += alpha*v;
                        }
                }
        }
        }
        }
}
