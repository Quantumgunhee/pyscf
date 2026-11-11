/* Copyright 2026 The PySCF Developers. All Rights Reserved.

   Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

 *
 * Author: Gunhee Park <gppark@caltech.edu>
 *
 * Tensor kernels of Lindblad coupled-cluster theory.
 * All tensors are complex and C-contiguous.
 */

#include <stdlib.h>
#include <complex.h>
#include "config.h"

/*
 * acc[n0,...,n5] += alpha * src[n0*s0 + ... + n5*s5],  alpha = alpha_re + i alpha_im
 *
 * acc is C-contiguous with the shape (n0,...,n5); src is an arbitrary
 * strided view (strides in units of elements).  Lower-dimensional tensors
 * are passed with leading dimensions of size 1.
 */
void LBLDaxpy_strided6(double complex *acc, double complex *src, int *shape,
                       long *strides, double alpha_re, double alpha_im)
{
        double complex alpha = alpha_re + alpha_im * _Complex_I;
        size_t n0 = shape[0], n1 = shape[1], n2 = shape[2];
        size_t n3 = shape[3], n4 = shape[4], n5 = shape[5];
        long s0 = strides[0], s1 = strides[1], s2 = strides[2];
        long s3 = strides[3], s4 = strides[4], s5 = strides[5];
#pragma omp parallel
{
        size_t i01, i0, i1, i2, i3, i4, i5;
        double complex *pacc;
        double complex *psrc;
#pragma omp for schedule(static)
        for (i01 = 0; i01 < n0 * n1; i01++) {
                i0 = i01 / n1;
                i1 = i01 % n1;
                pacc = acc + i01 * n2 * n3 * n4 * n5;
                for (i2 = 0; i2 < n2; i2++) {
                for (i3 = 0; i3 < n3; i3++) {
                for (i4 = 0; i4 < n4; i4++) {
                        psrc = src + i0*s0 + i1*s1 + i2*s2 + i3*s3 + i4*s4;
                        if (s5 == 1) {
                                for (i5 = 0; i5 < n5; i5++) {
                                        pacc[i5] += alpha * psrc[i5];
                                }
                        } else {
                                for (i5 = 0; i5 < n5; i5++) {
                                        pacc[i5] += alpha * psrc[i5*s5];
                                }
                        }
                        pacc += n5;
                } } }
        }
}
}
