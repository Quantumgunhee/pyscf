# Unrestricted (alpha/beta block) CCSD kernels used by pyscf.ftcc: amplitude residual (Stanton-Gauss
# intermediates), Lambda equations and response-density pieces, evaluated on a block of imaginary-time nodes.
#
# Ported from cqcpy (A. F. White), the companion library of kelvin (A. F. White and G. K.-L. Chan,
# J. Chem. Theory Comput. 14, 5690 (2018); J. Chem. Phys. 152, 224104 (2020)). The contraction sequence is
# cqcpy's; the code was transformed mechanically to run on a whole block of grid nodes (pyscf.ftcc._batch):
# amplitudes carry an optional leading grid axis, `X += c*einsum(...)` became einsum(..., out=X, alpha=c),
# transposes act on the trailing axes (tr), and intermediates seeded by integral blocks take the grid axis of
# the amplitudes (like). Each function was checked element-wise against the per-node original.
#
# Blocks: Fa, Fb one-electron (oo, ov, vo, vv); Ia, Ib antisymmetrized same-spin two-electron blocks;
# Iabab the alpha-beta blocks <p_a q_b | r_a s_b> (vvvv, vvvo, vvov, vovv, ovvv, vvoo, vovo, ovvo, voov,
# ovov, oovv, vooo, ovoo, oovo, ooov, oooo).
import numpy
from pyscf.ftcc._batch import einsum, tr, like

def _u_Stanton(T1a, T1b, T2aa, T2ab, T2bb, Faa, Fbb,
               Ia, Ib, Iabab, T1old, T2old, fac=1.0):

    # unpack
    T1aold, T1bold = T1old
    T2aaold, T2abold, T2bbold = T2old

    T2Aaa = T2aaold.copy()
    einsum('ai,bj->abij', T1aold, T1aold, out=T2Aaa, alpha=0.5)
    einsum('bi,aj->abij', T1aold, T1aold, out=T2Aaa, alpha=-0.5)
    T2Abb = T2bbold.copy()
    einsum('ai,bj->abij', T1bold, T1bold, out=T2Abb, alpha=0.5)
    einsum('bi,aj->abij', T1bold, T1bold, out=T2Abb, alpha=-0.5)
    T2Aab = T2abold.copy()
    einsum('ai,bj->abij', T1aold, T1bold, out=T2Aab, alpha=0.5)

    Fvva = like(Faa.vv, T1a)
    einsum('jb,aj->ab', Faa.ov, T1aold, out=Fvva, alpha=-0.5)
    einsum('ajcb,cj->ab', Ia.vovv, T1aold, out=Fvva, alpha=-1.0)
    einsum('ajbc,cj->ab', Iabab.vovv, T1bold, out=Fvva)
    einsum('jkbc,acjk->ab', Ia.oovv, T2Aaa, out=Fvva, alpha=-0.5)
    einsum('jkbc,acjk->ab', Iabab.oovv, T2Aab, out=Fvva, alpha=-1.0)

    Fvvb = like(Fbb.vv, T1b)
    einsum('jb,aj->ab', Fbb.ov, T1bold, out=Fvvb, alpha=-0.5)
    einsum('ajcb,cj->ab', Ib.vovv, T1bold, out=Fvvb, alpha=-1.0)
    einsum('jacb,cj->ab', Iabab.ovvv, T1aold, out=Fvvb)
    einsum('jkbc,acjk->ab', Ib.oovv, T2Abb, out=Fvvb, alpha=-0.5)
    einsum('kjcb,cakj->ab', Iabab.oovv, T2Aab, out=Fvvb, alpha=-1.0)

    Fooa = like(Faa.oo, T1a)
    einsum('jb,bi->ji', Faa.ov, T1aold, out=Fooa, alpha=0.5)
    einsum('jkib,bk->ji', Ia.ooov, T1aold, out=Fooa)
    einsum('jkib,bk->ji', Iabab.ooov, T1bold, out=Fooa)
    einsum('jkbc,bcik->ji', Ia.oovv, T2Aaa, out=Fooa, alpha=0.5)
    einsum('jkbc,bcik->ji', Iabab.oovv, T2Aab, out=Fooa)

    Foob = like(Fbb.oo, T1b)
    einsum('jb,bi->ji', Fbb.ov, T1bold, out=Foob, alpha=0.5)
    einsum('jkib,bk->ji', Ib.ooov, T1bold, out=Foob)
    einsum('kjbi,bk->ji', Iabab.oovo, T1aold, out=Foob)
    einsum('jkbc,bcik->ji', Ib.oovv, T2Abb, out=Foob, alpha=0.5)
    einsum('kjcb,cbki->ji', Iabab.oovv, T2Aab, out=Foob)
    del T2Aaa
    del T2Aab
    del T2Abb

    Fova = like(Faa.ov, T1a)
    einsum('jkbc,ck->jb', Ia.oovv, T1aold, out=Fova)
    einsum('jkbc,ck->jb', Iabab.oovv, T1bold, out=Fova)

    Fovb = like(Fbb.ov, T1b)
    einsum('jkbc,ck->jb', Ib.oovv, T1bold, out=Fovb)
    einsum('kjcb,ck->jb', Iabab.oovv, T1aold, out=Fovb)

    einsum('ab,bi->ai', Fvva, T1aold, out=T1a, alpha=fac)
    einsum('ab,bi->ai', Fvvb, T1bold, out=T1b, alpha=fac)
    einsum('ji,aj->ai', Fooa, T1aold, out=T1a, alpha=-fac)
    einsum('ji,aj->ai', Foob, T1bold, out=T1b, alpha=-fac)
    einsum('jb,abij->ai', Fova, T2aaold, out=T1a, alpha=fac)
    einsum('jb,abij->ai', Fovb, T2abold, out=T1a, alpha=fac)
    einsum('jb,abij->ai', Fovb, T2bbold, out=T1b, alpha=fac)
    einsum('jb,baji->ai', Fova, T2abold, out=T1b, alpha=fac)

    einsum('ajbi,bj->ai', Ia.vovo, T1aold, out=T1a, alpha=-fac)
    einsum('ajib,bj->ai', Iabab.voov, T1bold, out=T1a, alpha=fac)
    einsum('ajbi,bj->ai', Ib.vovo, T1bold, out=T1b, alpha=-fac)
    einsum('jabi,bj->ai', Iabab.ovvo, T1aold, out=T1b, alpha=fac)

    einsum('ajbc,bcij->ai', Ia.vovv, T2aaold, out=T1a, alpha=fac*0.5)
    einsum('ajbc,bcij->ai', Iabab.vovv, T2abold, out=T1a, alpha=2*fac*0.5)
    einsum('ajbc,bcij->ai', Ib.vovv, T2bbold, out=T1b, alpha=fac*0.5)
    einsum('jacb,cbji->ai', Iabab.ovvv, T2abold, out=T1b, alpha=2*fac*0.5)

    einsum('jkib,abjk->ai', Ia.ooov, T2aaold, out=T1a, alpha=-fac*0.5)
    einsum('jkib,abjk->ai', Iabab.ooov, T2abold, out=T1a, alpha=-fac)
    einsum('jkib,abjk->ai', Ib.ooov, T2bbold, out=T1b, alpha=-fac*0.5)
    einsum('kjbi,bakj->ai', Iabab.oovo, T2abold, out=T1b, alpha=-fac)

    T2Baa = T2aaold.copy()
    einsum('ai,bj->abij', T1aold, T1aold, out=T2Baa)
    einsum('bi,aj->abij', T1aold, T1aold, out=T2Baa, alpha=-1.0)
    T2Bbb = T2bbold.copy()
    einsum('ai,bj->abij', T1bold, T1bold, out=T2Bbb)
    einsum('bi,aj->abij', T1bold, T1bold, out=T2Bbb, alpha=-1.0)
    T2Bab = T2abold.copy()
    einsum('ai,bj->abij', T1aold, T1bold, out=T2Bab)

    Wo_aaaa = like(Ia.oooo, T2aa)
    einsum('klic,cj->klij', Ia.ooov, T1aold, out=Wo_aaaa)
    einsum('kljc,ci->klij', Ia.ooov, T1aold, out=Wo_aaaa, alpha=-1.0)
    einsum('klcd,cdij->klij', Ia.oovv, T2Baa, out=Wo_aaaa, alpha=0.25)
    Wo_bbbb = like(Ib.oooo, T2bb)
    einsum('klic,cj->klij', Ib.ooov, T1bold, out=Wo_bbbb)
    einsum('kljc,ci->klij', Ib.ooov, T1bold, out=Wo_bbbb, alpha=-1.0)
    einsum('klcd,cdij->klij', Ib.oovv, T2Bbb, out=Wo_bbbb, alpha=0.25)
    Wo_abab = like(Iabab.oooo, T2ab)
    einsum('klic,cj->klij', Iabab.ooov, T1bold, out=Wo_abab)
    einsum('klcj,ci->klij', Iabab.oovo, T1aold, out=Wo_abab)
    einsum('klcd,cdij->klij', Iabab.oovv, T2Bab, out=Wo_abab, alpha=0.5)
    einsum('klij,abkl->abij', Wo_aaaa, T2Baa, out=T2aa, alpha=fac*0.5)
    einsum('klij,abkl->abij', Wo_bbbb, T2Bbb, out=T2bb, alpha=fac*0.5)
    einsum('klij,abkl->abij', Wo_abab, T2Bab, out=T2ab, alpha=fac)
    del Wo_aaaa
    del Wo_bbbb
    del Wo_abab

    Wv_aaaa = like(Ia.vvvv, T2aa)
    einsum('akcd,bk->abcd', Ia.vovv, T1aold, out=Wv_aaaa, alpha=-1.0)
    einsum('bkcd,ak->abcd', Ia.vovv, T1aold, out=Wv_aaaa)
    einsum('klcd,abkl->abcd', Ia.oovv, T2Baa, out=Wv_aaaa, alpha=0.25)
    Wv_bbbb = like(Ib.vvvv, T2bb)
    einsum('akcd,bk->abcd', Ib.vovv, T1bold, out=Wv_bbbb, alpha=-1.0)
    einsum('bkcd,ak->abcd', Ib.vovv, T1bold, out=Wv_bbbb)
    einsum('klcd,abkl->abcd', Ib.oovv, T2Bbb, out=Wv_bbbb, alpha=0.25)
    Wv_abab = like(Iabab.vvvv, T2ab)
    einsum('akcd,bk->abcd', Iabab.vovv, T1bold, out=Wv_abab, alpha=-1.0)
    einsum('kbcd,ak->abcd', Iabab.ovvv, T1aold, out=Wv_abab, alpha=-1.0)
    einsum('klcd,abkl->abcd', Iabab.oovv, T2Bab, out=Wv_abab, alpha=0.5)
    einsum('abcd,cdij->abij', Wv_aaaa, T2Baa, out=T2aa, alpha=fac*0.5)
    einsum('abcd,cdij->abij', Wv_bbbb, T2Bbb, out=T2bb, alpha=fac*0.5)
    einsum('abcd,cdij->abij', Wv_abab, T2Bab, out=T2ab, alpha=fac)
    del T2Baa
    del T2Bab
    del T2Bbb
    del Wv_aaaa
    del Wv_bbbb
    del Wv_abab

    aatemp = einsum('bkcj,ci,ak->abij', Ia.vovo, T1aold, T1aold)
    bbtemp = einsum('bkcj,ci,ak->abij', Ib.vovo, T1bold, T1bold)
    abtemp = -einsum('kbcj,ci,ak->abij', Iabab.ovvo, T1aold, T1aold)
    abtemp += -einsum('akcj,ci,bk->abij', Iabab.vovo, T1aold, T1bold)
    abtemp += -einsum('kbic,cj,ak->abij', Iabab.ovov, T1bold, T1aold)
    abtemp += -einsum('akic,cj,bk->abij', Iabab.voov, T1bold, T1bold)
    aatemp = aatemp + tr(aatemp, (1, 0, 3, 2))\
        - tr(aatemp, (1, 0, 2, 3))\
        - tr(aatemp, (0, 1, 3, 2))
    bbtemp = bbtemp + tr(bbtemp, (1, 0, 3, 2))\
        - tr(bbtemp, (1, 0, 2, 3))\
        - tr(bbtemp, (0, 1, 3, 2))
    T2aa += fac*aatemp
    T2bb += fac*bbtemp
    T2ab += fac*abtemp
    del aatemp
    del abtemp
    del bbtemp

    TTTaa = 0.5*T2aaold + einsum('dj,bl->dbjl', T1aold, T1aold)
    TTTbb = 0.5*T2bbold + einsum('dj,bl->dbjl', T1bold, T1bold)
    TTTab = 0.5*T2abold + einsum('dj,bl->dbjl', T1aold, T1bold)

    W_ovvo = -like(tr(Ia.vovo, (1, 0, 2, 3)), T2aa)
    einsum('bkcd,dj->kbcj', Ia.vovv, T1aold, out=W_ovvo, alpha=-1.0)
    einsum('kljc,bl->kbcj', Ia.ooov, T1aold, out=W_ovvo)
    einsum('klcd,dbjl->kbcj', Ia.oovv, TTTaa, out=W_ovvo, alpha=-1.0)
    einsum('klcd,bdjl->kbcj', Iabab.oovv, T2abold, out=W_ovvo, alpha=0.5)

    W_OVVO = -like(tr(Ib.vovo, (1, 0, 2, 3)), T2bb)
    einsum('bkcd,dj->kbcj', Ib.vovv, T1bold, out=W_OVVO, alpha=-1.0)
    einsum('kljc,bl->kbcj', Ib.ooov, T1bold, out=W_OVVO)
    einsum('klcd,dbjl->kbcj', Ib.oovv, TTTbb, out=W_OVVO, alpha=-1.0)
    einsum('lkdc,dblj->kbcj', Iabab.oovv, T2abold, out=W_OVVO, alpha=0.5)

    W_oVvO = like(Iabab.ovvo, T2ab)
    einsum('kbcd,dj->kbcj', Iabab.ovvv, T1bold, out=W_oVvO)
    einsum('klcj,bl->kbcj', Iabab.oovo, T1bold, out=W_oVvO, alpha=-1.0)
    einsum('klcd,dbjl->kbcj', Iabab.oovv, TTTbb, out=W_oVvO, alpha=-1.0)
    einsum('klcd,dblj->kbcj', Ia.oovv, T2abold, out=W_oVvO, alpha=0.5)

    W_OvVo = like(tr(Iabab.voov, (1, 0, 3, 2)), T2ab)
    einsum('bkdc,dj->kbcj', Iabab.vovv, T1aold, out=W_OvVo)
    einsum('lkjc,bl->kbcj', Iabab.ooov, T1aold, out=W_OvVo, alpha=-1.0)
    einsum('lkdc,dbjl->kbcj', Iabab.oovv, TTTaa, out=W_OvVo, alpha=-1.0)
    einsum('klcd,bdjl->kbcj', Ib.oovv, T2abold, out=W_OvVo, alpha=0.5)

    W_oVVo = -like(tr(Iabab.ovov, (0, 1, 3, 2)), T2ab)
    einsum('kbdc,dj->kbcj', Iabab.ovvv, T1aold, out=W_oVVo, alpha=-1.0)
    einsum('kljc,bl->kbcj', Iabab.ooov, T1bold, out=W_oVVo)
    einsum('kldc,dbjl->kbcj', Iabab.oovv, TTTab, out=W_oVVo)

    W_OvvO = -like(tr(Iabab.vovo, (1, 0, 2, 3)), T2ab)
    einsum('bkcd,dj->kbcj', Iabab.vovv, T1bold, out=W_OvvO, alpha=-1.0)
    einsum('lkcj,bl->kbcj', Iabab.oovo, T1aold, out=W_OvvO)
    einsum('lkcd,bdlj->kbcj', Iabab.oovv, TTTab, out=W_OvvO)

    ATaa = einsum('kbcj,acik->abij', W_ovvo, T2aaold)
    einsum('kbcj,acik->abij', W_OvVo, T2abold, out=ATaa)
    ATbb = einsum('kbcj,acik->abij', W_OVVO, T2bbold)
    einsum('kbcj,caki->abij', W_oVvO, T2abold, out=ATbb)
    ATaa = ATaa - tr(ATaa, (0, 1, 3, 2))\
        - tr(ATaa, (1, 0, 2, 3))\
        + tr(ATaa, (1, 0, 3, 2))
    ATbb = ATbb - tr(ATbb, (0, 1, 3, 2))\
        - tr(ATbb, (1, 0, 2, 3))\
        + tr(ATbb, (1, 0, 3, 2))

    ATab = einsum('kbcj,acik->abij', W_oVvO, T2aaold)
    einsum('kbcj,acik->abij', W_OVVO, T2abold, out=ATab)
    einsum('kacj,cbik->abij', W_OvvO, T2abold, out=ATab)
    einsum('kbci,ackj->abij', W_oVVo, T2abold, out=ATab)
    einsum('kaci,cbkj->abij', W_ovvo, T2abold, out=ATab)
    einsum('kaci,cbkj->abij', W_OvVo, T2bbold, out=ATab)
    T2aa += fac*ATaa
    T2ab += fac*ATab
    T2bb += fac*ATbb

    del W_ovvo
    del W_OVVO
    del W_oVvO
    del W_OvVo
    del W_oVVo
    del W_OvvO

    einsum('jb,aj->ab', Fova, T1aold, out=Fvva, alpha=-0.5)
    einsum('jb,aj->ab', Fovb, T1bold, out=Fvvb, alpha=-0.5)
    ATaa = einsum('bc,acij->abij', Fvva, T2aaold)
    einsum('bkij,ak->abij', Ia.vooo, T1aold, out=ATaa)
    ATaa -= tr(ATaa, (1, 0, 2, 3))
    ATbb = einsum('bc,acij->abij', Fvvb, T2bbold)
    einsum('bkij,ak->abij', Ib.vooo, T1bold, out=ATbb)
    ATbb -= tr(ATbb, (1, 0, 2, 3))
    ATab = einsum('bc,acij->abij', Fvvb, T2abold)
    einsum('ac,cbij->abij', Fvva, T2abold, out=ATab)
    einsum('kbij,ak->abij', Iabab.ovoo, T1aold, out=ATab, alpha=-1.0)
    einsum('akij,bk->abij', Iabab.vooo, T1bold, out=ATab, alpha=-1.0)
    T2aa += fac*ATaa
    T2ab += fac*ATab
    T2bb += fac*ATbb

    einsum('jb,bi->ji', Fova, T1aold, out=Fooa, alpha=0.5)
    einsum('jb,bi->ji', Fovb, T1bold, out=Foob, alpha=0.5)
    ATaa = einsum('kj,abik->abij', Fooa, T2aaold)
    einsum('abcj,ci->abij', Ia.vvvo, T1aold, out=ATaa, alpha=-1.0)
    ATaa -= tr(ATaa, (0, 1, 3, 2))
    ATbb = einsum('kj,abik->abij', Foob, T2bbold)
    einsum('abcj,ci->abij', Ib.vvvo, T1bold, out=ATbb, alpha=-1.0)
    ATbb -= tr(ATbb, (0, 1, 3, 2))
    ATab = einsum('kj,abik->abij', Foob, T2abold)
    einsum('ki,abkj->abij', Fooa, T2abold, out=ATab)
    einsum('abcj,ci->abij', Iabab.vvvo, T1aold, out=ATab, alpha=-1.0)
    einsum('abic,cj->abij', Iabab.vvov, T1bold, out=ATab, alpha=-1.0)
    T2aa -= fac*ATaa
    T2ab -= fac*ATab
    T2bb -= fac*ATbb


def _u_LS_TS(L1a, L1b, Ia, Ib, Iabab, T1aold, T1bold, fac=1.0):
    einsum('jiba,bj->ia', Ia.oovv, T1aold, out=L1a, alpha=fac)
    einsum('ijab,bj->ia', Iabab.oovv, T1bold, out=L1a, alpha=fac)
    einsum('jiba,bj->ia', Ib.oovv, T1bold, out=L1b, alpha=fac)
    einsum('jiba,bj->ia', Iabab.oovv, T1aold, out=L1b, alpha=fac)


def _uccsd_Lambda_opt(L1a, L1b, L2aa, L2ab, L2bb, Fa, Fb, Ia, Ib, Iabab,
                      L1olds, L2olds, T1olds, T2olds, fac=1.0):

    # unpack
    L1aold, L1bold = L1olds
    L2aaold, L2abold, L2bbold = L2olds
    T1aold, T1bold = T1olds
    T2aaold, T2abold, T2bbold = T2olds

    TTempaa = 0.5*T2aaold + einsum('bj,ck->bcjk', T1aold, T1aold)
    TTempab = 0.5*T2abold + einsum('bj,ck->bcjk', T1aold, T1bold)
    TTempbb = 0.5*T2bbold + einsum('bj,ck->bcjk', T1bold, T1bold)

    Ivovos1 = einsum('aibc,ck->aibk', Ia.vovv, T1aold)
    IVOVOs1 = einsum('aibc,ck->aibk', Ib.vovv, T1bold)
    IvOvOs1 = einsum('aibc,ck->aibk', Iabab.vovv, T1bold)
    IVoVos1 = einsum('iacb,ck->aibk', Iabab.ovvv, T1aold)
    IvOVos1 = -einsum('aicb,ck->aibk', Iabab.vovv, T1aold)
    IVovOs1 = -einsum('iabc,ck->aibk', Iabab.ovvv, T1bold)

    Ivovos2 = einsum('bj,jika->biak', T1aold, Ia.ooov)
    IVOVOs2 = einsum('bj,jika->biak', T1bold, Ib.ooov)
    IvOvOs2 = -einsum('bj,jiak->biak', T1aold, Iabab.oovo)
    IVoVos2 = -einsum('bj,ijka->biak', T1bold, Iabab.ooov)
    IvOVos2 = einsum('bj,jika->biak', T1aold, Iabab.ooov)
    IVovOs2 = einsum('bj,ijak->biak', T1bold, Iabab.oovo)

    Ivovvs = einsum('ck,kiab->ciab', T1aold, Ia.oovv)
    IVOVVs = einsum('ck,kiab->ciab', T1bold, Ib.oovv)
    IVoVvs = einsum('ck,ikba->ciab', T1bold, Iabab.oovv)
    IvOvVs = einsum('ck,kiab->ciab', T1aold, Iabab.oovv)
    IvOVvs = -einsum('ck,kiba->ciab', T1aold, Iabab.oovv)
    IVovVs = -einsum('ck,ikab->ciab', T1bold, Iabab.oovv)

    Iooovs = einsum('ikbc,bj->ikjc', Ia.oovv, T1aold)
    IOOOVs = einsum('ikbc,bj->ikjc', Ib.oovv, T1bold)
    IOoOvs = einsum('kicb,bj->ikjc', Iabab.oovv, T1bold)
    IoOoVs = einsum('ikbc,bj->ikjc', Iabab.oovv, T1aold)
    IoOOvs = -einsum('ikcb,bj->ikjc', Iabab.oovv, T1bold)
    IOooVs = -einsum('kibc,bj->ikjc', Iabab.oovv, T1aold)

    Iovs = einsum('ikac,ck->ia', Ia.oovv, T1aold)
    einsum('ikac,ck->ia', Iabab.oovv, T1bold, out=Iovs)
    IOVs = einsum('ikac,ck->ia', Ib.oovv, T1bold)
    einsum('kica,ck->ia', Iabab.oovv, T1aold, out=IOVs)

    # OO
    ITooa = einsum('ib,bj->ij', Fa.ov, T1aold) + Fa.oo\
        + einsum('ikbc,bcjk->ij', Ia.oovv, TTempaa)\
        + einsum('ikbc,bcjk->ij', Iabab.oovv, TTempab)\
        + 0.5*einsum('ikcb,cbjk->ij', Iabab.oovv, T2abold)\
        + einsum('ijkb,bj->ik', Ia.ooov, T1aold)\
        + einsum('ijkb,bj->ik', Iabab.ooov, T1bold)
    einsum('ja,ij->ia', L1aold, ITooa, out=L1a, alpha=-fac)
    tempa = einsum('ikab,jk->ijab', L2aaold, ITooa)
    tempa -= tr(tempa, (1, 0, 2, 3))
    L2aa -= fac*tempa
    del tempa
    tempab = einsum('kjab,ik->ijab', L2abold, ITooa)
    del ITooa
    IToob = einsum('ib,bj->ij', Fb.ov, T1bold) + Fb.oo\
        + einsum('ikbc,bcjk->ij', Ib.oovv, TTempbb)\
        + einsum('kicb,cbkj->ij', Iabab.oovv, TTempab)\
        + 0.5*einsum('kibc,bckj->ij', Iabab.oovv, T2abold)\
        + einsum('ijkb,bj->ik', Ib.ooov, T1bold)\
        + einsum('jibk,bj->ik', Iabab.oovo, T1aold)
    einsum('ja,ij->ia', L1bold, IToob, out=L1b, alpha=-fac)
    tempb = einsum('ikab,jk->ijab', L2bbold, IToob)
    tempb -= tr(tempb, (1, 0, 2, 3))
    L2bb -= fac*tempb
    del tempb
    einsum('ikab,jk->ijab', L2abold, IToob, out=tempab)
    del IToob
    L2ab -= fac*tempab
    del tempab

    # VV
    ITvva = einsum('ja,bj->ba', Fa.ov, T1aold) - Fa.vv\
        - einsum('bkac,ck->ba', Ia.vovv, T1aold)\
        - einsum('bkac,ck->ba', Iabab.vovv, T1bold)
    einsum('jkac,bcjk->ba', Ia.oovv, TTempaa, out=ITvva)
    einsum('jkac,bcjk->ba', Iabab.oovv, TTempab, out=ITvva)
    einsum('kjac,bckj->ba', Iabab.oovv, T2abold, out=ITvva, alpha=0.5)
    einsum('ib,ba->ia', L1aold, ITvva, out=L1a, alpha=-fac)
    tempa = einsum('ijac,cb->ijab', L2aaold, ITvva)
    tempa -= tr(tempa, (0, 1, 3, 2))
    tempab = einsum('ijcb,ca->ijab', L2abold, ITvva)
    del ITvva
    ITvvb = einsum('ja,bj->ba', Fb.ov, T1bold) - Fb.vv\
        - einsum('bkac,ck->ba', Ib.vovv, T1bold)\
        - einsum('kbca,ck->ba', Iabab.ovvv, T1aold)
    einsum('jkac,bcjk->ba', Ib.oovv, TTempbb, out=ITvvb)
    einsum('kjca,cbkj->ba', Iabab.oovv, TTempab, out=ITvvb)
    einsum('jkca,cbjk->ba', Iabab.oovv, T2abold, out=ITvvb, alpha=0.5)
    einsum('ib,ba->ia', L1bold, ITvvb, out=L1b, alpha=-fac)
    tempb = einsum('ijac,cb->ijab', L2bbold, ITvvb)
    tempb -= tr(tempb, (0, 1, 3, 2))
    einsum('ijac,cb->ijab', L2abold, ITvvb, out=tempab)
    del ITvvb

    L2aa -= fac*tempa
    L2ab -= fac*tempab
    L2bb -= fac*tempb

    # OOVV
    IToovvs1 = einsum('kida,bdjk->ijab', Ia.oovv, T2aaold)
    einsum('ikad,bdjk->ijab', Iabab.oovv, T2abold, out=IToovvs1)
    einsum('ciba,bj->ijac', Ivovvs, T1aold, out=IToovvs1, alpha=-1.0)
    einsum('jb,ijab->ia', L1aold, IToovvs1, out=L1a, alpha=fac)
    del IToovvs1

    ITOOVVs1 = einsum('kica,bcjk->ijab', Ib.oovv, T2bbold)
    einsum('kica,cbkj->ijab', Iabab.oovv, T2abold, out=ITOOVVs1)
    einsum('ciba,bj->ijac', IVOVVs, T1bold, out=ITOOVVs1, alpha=-1.0)
    einsum('jb,ijab->ia', L1bold, ITOOVVs1, out=L1b, alpha=fac)
    del ITOOVVs1

    IToOvVs1 = einsum('kica,cbkj->ijab', Ia.oovv, T2abold)
    einsum('ikac,bcjk->ijab', Iabab.oovv, T2bbold, out=IToOvVs1)
    einsum('ciba,bj->ijac', IVoVvs, T1bold, out=IToOvVs1, alpha=-1.0)
    einsum('jb,ijab->ia', L1bold, IToOvVs1, out=L1a, alpha=fac)
    del IToOvVs1

    ITOoVvs1 = einsum('kica,bcjk->ijab', Iabab.oovv, T2aaold)
    einsum('kica,bcjk->ijab', Ib.oovv, T2abold, out=ITOoVvs1)
    einsum('ciba,bj->ijac', IvOvVs, T1aold, out=ITOoVvs1, alpha=-1.0)
    einsum('jb,ijab->ia', L1aold, ITOoVvs1, out=L1b, alpha=fac)
    del ITOoVvs1

    # VOOO
    ITvooos = einsum('cibk,bj->cijk', Ia.vovo, T1aold)
    ITvooos += 0.5*Ia.vooo
    einsum('ic,bcjk->bijk', Fa.ov, T2aaold, out=ITvooos, alpha=0.5)
    einsum('ijkl,bj->bikl', Ia.oooo, T1aold, out=ITvooos, alpha=0.5)
    einsum('kilc,bcjk->bilj', Ia.ooov, T2aaold, out=ITvooos)
    einsum('iklc,bcjk->bilj', Iabab.ooov, T2abold, out=ITvooos, alpha=-1.0)
    einsum('bicl,ck->bilk', Ivovos2, T1aold, out=ITvooos, alpha=-1.0)
    einsum('dibc,bcjk->dijk', Ia.vovv, TTempaa, out=ITvooos, alpha=0.5)
    einsum('id,cdkl->cikl', Iovs, T2aaold, out=ITvooos, alpha=0.5)
    einsum('ikjc,cdkl->dijl', Iooovs, T2aaold, out=ITvooos, alpha=-1.0)
    einsum('ikjc,dclk->dijl', IoOoVs, T2abold, out=ITvooos, alpha=-1.0)
    einsum('bicd,cdkl->bikl', Ivovvs, TTempaa, out=ITvooos, alpha=-0.5)
    einsum('jkab,bijk->ia', L2aaold, ITvooos, out=L1a, alpha=fac)
    del ITvooos

    ITVOOOs = einsum('cibk,bj->cijk', Ib.vovo, T1bold)
    ITVOOOs += 0.5*Ib.vooo
    einsum('ic,bcjk->bijk', Fb.ov, T2bbold, out=ITVOOOs, alpha=0.5)
    einsum('ijkl,bj->bikl', Ib.oooo, T1bold, out=ITVOOOs, alpha=0.5)
    einsum('kilc,bcjk->bilj', Ib.ooov, T2bbold, out=ITVOOOs)
    einsum('kicl,cbkj->bilj', Iabab.oovo, T2abold, out=ITVOOOs, alpha=-1.0)
    einsum('bicl,ck->bilk', IVOVOs2, T1bold, out=ITVOOOs, alpha=-1.0)
    einsum('dibc,bcjk->dijk', Ib.vovv, TTempbb, out=ITVOOOs, alpha=0.5)
    einsum('id,cdkl->cikl', IOVs, T2bbold, out=ITVOOOs, alpha=0.5)
    einsum('ikjc,cdkl->dijl', IOOOVs, T2bbold, out=ITVOOOs, alpha=-1.0)
    einsum('ikjc,cdkl->dijl', IOoOvs, T2abold, out=ITVOOOs, alpha=-1.0)
    einsum('bicd,cdkl->bikl', IVOVVs, TTempbb, out=ITVOOOs, alpha=-0.5)
    einsum('jkab,bijk->ia', L2bbold, ITVOOOs, out=L1b, alpha=fac)
    del ITVOOOs

    ITVooOs = -einsum('icbk,bj->cijk', Iabab.ovvo, T1aold)
    ITVooOs -= 0.5*tr(Iabab.ovoo, (1, 0, 2, 3))
    einsum('ic,cbjk->bijk', Fa.ov, T2abold, out=ITVooOs, alpha=-0.5)
    einsum('ijkl,bj->bikl', Iabab.oooo, T1bold, out=ITVooOs, alpha=0.5)
    einsum('kilc,cbkj->bilj', Ia.ooov, T2abold, out=ITVooOs)
    einsum('iklc,bcjk->bilj', Iabab.ooov, T2bbold, out=ITVooOs, alpha=-1.0)
    einsum('bicl,ck->bilk', IVoVos2, T1bold, out=ITVooOs, alpha=-1.0)
    einsum('idbc,bcjk->dijk', Iabab.ovvv, TTempab, out=ITVooOs, alpha=-0.5)
    einsum('idcb,cbjk->dijk', Iabab.ovvv, T2abold, out=ITVooOs, alpha=-0.25)
    einsum('id,dckl->cikl', Iovs, T2abold, out=ITVooOs, alpha=-0.5)
    einsum('ikjc,cdkl->dijl', Iooovs, T2abold, out=ITVooOs, alpha=-1.0)
    einsum('ikjc,cdkl->dijl', IoOoVs, T2bbold, out=ITVooOs, alpha=-1.0)
    einsum('bicd,cdkl->bikl', IVovVs, TTempab, out=ITVooOs, alpha=-0.5)
    einsum('bicd,dckl->bikl', IVoVvs, T2abold, out=ITVooOs, alpha=0.25)
    einsum('jkab,bijk->ia', L2abold, ITVooOs, out=L1a, alpha=fac)
    del ITVooOs

    ITvOOos = -einsum('cikb,bj->cijk', Iabab.voov, T1bold)
    ITvOOos -= 0.5*tr(Iabab.vooo, (0, 1, 3, 2))
    einsum('ic,bckj->bijk', Fb.ov, T2abold, out=ITvOOos, alpha=-0.5)
    einsum('jilk,bj->bikl', Iabab.oooo, T1aold, out=ITvOOos, alpha=0.5)
    einsum('kilc,bcjk->bilj', Ib.ooov, T2abold, out=ITvOOos)
    einsum('kicl,bcjk->bilj', Iabab.oovo, T2aaold, out=ITvOOos, alpha=-1.0)
    einsum('bicl,ck->bilk', IvOvOs2, T1aold, out=ITvOOos, alpha=-1.0)
    einsum('dicb,cbkj->dijk', Iabab.vovv, TTempab, out=ITvOOos, alpha=-0.5)
    einsum('dibc,bckj->dijk', Iabab.vovv, T2abold, out=ITvOOos, alpha=-0.25)
    einsum('id,cdlk->cikl', IOVs, T2abold, out=ITvOOos, alpha=-0.5)
    einsum('ikjc,cdkl->dijl', IOoOvs, T2aaold, out=ITvOOos, alpha=-1.0)
    einsum('ikjc,dclk->dijl', IOOOVs, T2abold, out=ITvOOos, alpha=-1.0)
    einsum('bicd,dclk->bikl', IvOVvs, TTempab, out=ITvOOos, alpha=-0.5)
    einsum('bicd,cdlk->bikl', IvOvVs, T2abold, out=ITvOOos, alpha=0.25)
    einsum('kjba,bijk->ia', L2abold, ITvOOos, out=L1b, alpha=fac)
    del ITvOOos

    ITVoOos = einsum('ickb,bj->cijk', Iabab.ovov, T1bold)
    ITVoOos += 0.5*tr(Iabab.ovoo, (1, 0, 3, 2))
    einsum('ic,cbkj->bijk', Fa.ov, T2abold, out=ITVoOos, alpha=0.5)
    einsum('ijlk,bj->bikl', Iabab.oooo, T1bold, out=ITVoOos, alpha=-0.5)
    einsum('ikcl,cbjk->bilj', Iabab.oovo, T2abold, out=ITVoOos, alpha=-1.0)
    einsum('bicl,ck->bilk', IVovOs2, T1aold, out=ITVoOos, alpha=-1.0)
    einsum('idcb,cbkj->dijk', Iabab.ovvv, TTempab, out=ITVoOos, alpha=0.5)
    einsum('idbc,bckj->dijk', Iabab.ovvv, T2abold, out=ITVoOos, alpha=0.25)
    einsum('id,dclk->cikl', Iovs, T2abold, out=ITVoOos, alpha=0.5)
    einsum('ikjc,cdlk->dijl', IoOOvs, T2abold, out=ITVoOos)
    einsum('bicd,dclk->bikl', IVoVvs, TTempab, out=ITVoOos, alpha=-0.5)
    einsum('bicd,cdlk->bikl', IVovVs, T2abold, out=ITVoOos, alpha=0.25)
    einsum('kjab,bijk->ia', L2abold, ITVoOos, out=L1a, alpha=-fac)
    del ITVoOos

    ITvOoOs = einsum('cibk,bj->cijk', Iabab.vovo, T1aold)
    ITvOoOs += 0.5*Iabab.vooo
    einsum('ic,bcjk->bijk', Fb.ov, T2abold, out=ITvOoOs, alpha=0.5)
    einsum('jikl,bj->bikl', Iabab.oooo, T1aold, out=ITvOoOs, alpha=-0.5)
    einsum('kilc,bckj->bilj', Iabab.ooov, T2abold, out=ITvOoOs, alpha=-1.0)
    einsum('bicl,ck->bilk', IvOVos2, T1bold, out=ITvOoOs, alpha=-1.0)
    einsum('dibc,bcjk->dijk', Iabab.vovv, TTempab, out=ITvOoOs, alpha=0.5)
    einsum('dicb,cbjk->dijk', Iabab.vovv, T2abold, out=ITvOoOs, alpha=0.25)
    einsum('id,cdkl->cikl', IOVs, T2abold, out=ITvOoOs, alpha=0.5)
    einsum('ikjc,dckl->dijl', IOooVs, T2abold, out=ITvOoOs)
    einsum('bicd,cdkl->bikl', IvOvVs, TTempab, out=ITvOoOs, alpha=-0.5)
    einsum('bicd,dckl->bikl', IvOVvs, T2abold, out=ITvOoOs, alpha=0.25)
    einsum('jkba,bijk->ia', L2abold, ITvOoOs, out=L1b, alpha=-fac)
    del ITvOoOs

    # VVVO
    ITvvvos = -0.5*like(Ia.vvvo, T2aaold)
    einsum('cjak,bj->cbak', Ia.vovo, T1aold, out=ITvvvos)
    einsum('ka,bcjk->bcaj', Fa.ov, T2aaold, out=ITvvvos, alpha=-0.5)
    einsum('cdab,bj->cdaj', Ia.vvvv, T1aold, out=ITvvvos, alpha=-0.5)
    einsum('dkca,bcjk->bdaj', Ia.vovv, T2aaold, out=ITvvvos, alpha=-1.0)
    einsum('dkac,bcjk->bdaj', Iabab.vovv, T2abold, out=ITvvvos)
    einsum('djak,bj->bdak', Ivovos1, T1aold, out=ITvvvos, alpha=-1.0)
    einsum('jkla,bcjk->bcal', Ia.ooov, TTempaa, out=ITvvvos, alpha=0.5)
    einsum('la,cdkl->cdak', Iovs, T2aaold, out=ITvvvos, alpha=-0.5)
    einsum('bkac,cdkl->bdal', Ivovvs, T2aaold, out=ITvvvos)
    einsum('bkac,dclk->bdal', IvOvVs, T2abold, out=ITvvvos)
    einsum('klja,cdkl->cdaj', Iooovs, TTempaa, out=ITvvvos, alpha=0.5)
    einsum('ikbc,cbak->ia', L2aaold, ITvvvos, out=L1a, alpha=fac)
    del ITvvvos

    ITVVVOs = -0.5*like(Ib.vvvo, T2aaold)
    einsum('cjak,bj->cbak', Ib.vovo, T1bold, out=ITVVVOs)
    einsum('ka,bcjk->bcaj', Fb.ov, T2bbold, out=ITVVVOs, alpha=-0.5)
    einsum('cdab,bj->cdaj', Ib.vvvv, T1bold, out=ITVVVOs, alpha=-0.5)
    einsum('dkca,bcjk->bdaj', Ib.vovv, T2bbold, out=ITVVVOs, alpha=-1.0)
    einsum('kdca,cbkj->bdaj', Iabab.ovvv, T2abold, out=ITVVVOs)
    einsum('djak,bj->bdak', IVOVOs1, T1bold, out=ITVVVOs, alpha=-1.0)
    einsum('jkla,bcjk->bcal', Ib.ooov, TTempbb, out=ITVVVOs, alpha=0.5)
    einsum('la,cdkl->cdak', IOVs, T2bbold, out=ITVVVOs, alpha=-0.5)
    einsum('bkac,cdkl->bdal', IVOVVs, T2bbold, out=ITVVVOs)
    einsum('bkac,cdkl->bdal', IVoVvs, T2abold, out=ITVVVOs)
    einsum('klja,cdkl->cdaj', IOOOVs, TTempbb, out=ITVVVOs, alpha=0.5)
    einsum('ikbc,cbak->ia', L2bbold, ITVVVOs, out=L1b, alpha=fac)
    del ITVVVOs

    ITVvvOs = 0.5*like(tr(Iabab.vvvo, (1, 0, 2, 3)), T2aaold)
    einsum('jcak,bj->cbak', Iabab.ovvo, T1aold, out=ITVvvOs, alpha=-1.0)
    einsum('ka,cbkj->bcaj', Fa.ov, T2abold, out=ITVvvOs, alpha=-0.5)
    einsum('dcab,bj->cdaj', Iabab.vvvv, T1bold, out=ITVvvOs, alpha=0.5)
    einsum('dkca,cbkj->bdaj', Ia.vovv, T2abold, out=ITVvvOs, alpha=-1.0)
    einsum('dkac,bcjk->bdaj', Iabab.vovv, T2bbold, out=ITVvvOs)
    einsum('djak,bj->bdak', IvOvOs1, T1bold, out=ITVvvOs, alpha=-1.0)
    einsum('kjal,cbkj->bcal', Iabab.oovo, TTempab, out=ITVvvOs, alpha=0.5)
    einsum('jkal,cbjk->bcal', Iabab.oovo, T2abold, out=ITVvvOs, alpha=0.25)
    einsum('la,dclk->cdak', Iovs, T2abold, out=ITVvvOs, alpha=-0.5)
    einsum('bkac,dckl->bdal', IVovVs, T2abold, out=ITVvvOs, alpha=-1.0)
    einsum('klja,dclk->cdaj', IOoOvs, TTempab, out=ITVvvOs, alpha=0.5)
    einsum('klja,dckl->cdaj', IoOOvs, T2abold, out=ITVvvOs, alpha=-0.25)
    einsum('ikbc,cbak->ia', L2abold, ITVvvOs, out=L1a, alpha=fac)
    del ITVvvOs

    ITvVVos = 0.5*like(tr(Iabab.vvov, (0, 1, 3, 2)), T2aaold)
    einsum('cjka,bj->cbak', Iabab.voov, T1bold, out=ITvVVos, alpha=-1.0)
    einsum('ka,bcjk->bcaj', Fb.ov, T2abold, out=ITvVVos, alpha=-0.5)
    einsum('cdba,bj->cdaj', Iabab.vvvv, T1aold, out=ITvVVos, alpha=0.5)
    einsum('kdca,bcjk->bdaj', Iabab.ovvv, T2aaold, out=ITvVVos)
    einsum('dkca,bcjk->bdaj', Ib.vovv, T2abold, out=ITvVVos, alpha=-1.0)
    einsum('djak,bj->bdak', IVoVos1, T1aold, out=ITvVVos, alpha=-1.0)
    einsum('jkla,bcjk->bcal', Iabab.ooov, TTempab, out=ITvVVos, alpha=0.5)
    einsum('kjla,bckj->bcal', Iabab.ooov, T2abold, out=ITvVVos, alpha=0.25)
    einsum('la,cdkl->cdak', IOVs, T2abold, out=ITvVVos, alpha=-0.5)
    einsum('bkac,cdlk->bdal', IvOVvs, T2abold, out=ITvVVos, alpha=-1.0)
    einsum('klja,cdkl->cdaj', IoOoVs, TTempab, out=ITvVVos, alpha=0.5)
    einsum('klja,cdlk->cdaj', IOooVs, T2abold, out=ITvVVos, alpha=-0.25)
    einsum('kicb,cbak->ia', L2abold, ITvVVos, out=L1b, alpha=fac)
    del ITvVVos

    ITVvVos = -0.5*like(tr(Iabab.vvov, (1, 0, 3, 2)), T2aaold)
    einsum('jcka,bj->cbak', Iabab.ovov, T1aold, out=ITVvVos)
    einsum('ka,cbjk->bcaj', Fb.ov, T2abold, out=ITVvVos, alpha=0.5)
    einsum('dcba,bj->cdaj', Iabab.vvvv, T1aold, out=ITVvVos, alpha=-0.5)
    einsum('dkca,cbjk->bdaj', Iabab.vovv, T2abold, out=ITVvVos)
    einsum('djak,bj->bdak', IvOVos1, T1bold, out=ITVvVos, alpha=-1.0)
    einsum('kjla,cbkj->bcal', Iabab.ooov, TTempab, out=ITVvVos, alpha=-0.5)
    einsum('jkla,cbjk->bcal', Iabab.ooov, T2abold, out=ITVvVos, alpha=-0.25)
    einsum('la,dckl->cdak', IOVs, T2abold, out=ITVvVos, alpha=0.5)
    einsum('bkac,cdkl->bdal', IVoVvs, T2aaold, out=ITVvVos)
    einsum('bkac,dclk->bdal', IVOVVs, T2abold, out=ITVvVos)
    einsum('klja,dclk->cdaj', IOooVs, TTempab, out=ITVvVos, alpha=0.5)
    einsum('klja,dckl->cdaj', IoOoVs, T2abold, out=ITVvVos, alpha=-0.25)
    einsum('kibc,cbak->ia', L2abold, ITVvVos, out=L1b, alpha=-fac)
    del ITVvVos

    ITvVvOs = -0.5*like(Iabab.vvvo, T2aaold)
    einsum('cjak,bj->cbak', Iabab.vovo, T1bold, out=ITvVvOs)
    einsum('ka,bckj->bcaj', Fa.ov, T2abold, out=ITvVvOs, alpha=0.5)
    einsum('cdab,bj->cdaj', Iabab.vvvv, T1bold, out=ITvVvOs, alpha=-0.5)
    einsum('kdac,bckj->bdaj', Iabab.ovvv, T2abold, out=ITvVvOs)
    einsum('djak,bj->bdak', IVovOs1, T1aold, out=ITvVvOs, alpha=-1.0)
    einsum('jkal,bcjk->bcal', Iabab.oovo, TTempab, out=ITvVvOs, alpha=-0.5)
    einsum('kjal,bckj->bcal', Iabab.oovo, T2abold, out=ITvVvOs, alpha=-0.25)
    einsum('la,cdlk->cdak', Iovs, T2abold, out=ITvVvOs, alpha=0.5)
    einsum('bkac,cdkl->bdal', Ivovvs, T2abold, out=ITvVvOs)
    einsum('bkac,cdkl->bdal', IvOvVs, T2bbold, out=ITvVvOs)
    einsum('klja,cdkl->cdaj', IoOOvs, TTempab, out=ITvVvOs, alpha=0.5)
    einsum('klja,cdlk->cdaj', IOoOvs, T2abold, out=ITvVvOs, alpha=-0.25)
    einsum('ikcb,cbak->ia', L2abold, ITvVvOs, out=L1a, alpha=-fac)
    del ITvVvOs

    # OV
    ITovs = Iovs + Fa.ov
    tempaa = einsum('jb,ia->ijab', L1aold, ITovs)
    tempab = einsum('jb,ia->ijab', L1bold, ITovs)
    del ITovs
    ITOVs = IOVs + Fb.ov
    tempaa += tr(tempaa, (1, 0, 3, 2))\
        - tr(tempaa, (0, 1, 3, 2))\
        - tr(tempaa, (1, 0, 2, 3))
    tempbb = einsum('jb,ia->ijab', L1bold, ITOVs)
    tempbb += tr(tempbb, (1, 0, 3, 2))\
        - tr(tempbb, (0, 1, 3, 2))\
        - tr(tempbb, (1, 0, 2, 3))
    einsum('ia,jb->ijab', L1aold, ITOVs, out=tempab)
    del ITOVs
    L2aa += fac*tempaa
    L2ab += fac*tempab
    L2bb += fac*tempbb

    # VOVV
    ITvovvs = Ivovvs - Ia.vovv
    tempaa = einsum('ic,cjab->ijab', L1aold, ITvovvs)
    del ITvovvs
    tempaa -= tr(tempaa, (1, 0, 2, 3))
    L2aa -= fac*tempaa

    ITVOVVs = IVOVVs - Ib.vovv
    tempbb = einsum('ic,cjab->ijab', L1bold, ITVOVVs)
    del ITVOVVs
    tempbb -= tr(tempbb, (1, 0, 2, 3))
    L2bb -= fac*tempbb

    ITvOvVs = IvOvVs - Iabab.vovv
    tempab = einsum('ic,cjab->ijab', L1aold, ITvOvVs)
    del ITvOvVs
    ITVovVs = IVovVs + tr(Iabab.ovvv, (1, 0, 2, 3))
    einsum('jc,ciab->ijab', L1bold, ITVovVs, out=tempab, alpha=-1.0)
    del ITVovVs
    L2ab -= fac*tempab

    # OOOV
    ITooovs = Iooovs + Ia.ooov
    tempaa = einsum('ka,ijkb->ijab', L1aold, ITooovs)
    tempaa -= tr(tempaa, (0, 1, 3, 2))
    del ITooovs
    ITOOOVs = IOOOVs + Ib.ooov
    tempbb = einsum('ka,ijkb->ijab', L1bold, ITOOOVs)
    tempbb -= tr(tempbb, (0, 1, 3, 2))
    del ITOOOVs
    IToOoVs = IoOoVs + Iabab.ooov
    tempab = einsum('ka,ijkb->ijab', L1aold, IToOoVs)
    del IToOoVs
    IToOOvs = IoOOvs - tr(Iabab.oovo, (0, 1, 3, 2))
    einsum('kb,ijka->ijab', L1bold, IToOOvs, out=tempab, alpha=-1.0)
    del IToOOvs
    L2aa -= fac*tempaa
    L2ab -= fac*tempab
    L2bb -= fac*tempbb

    # VOVO
    ITvovos = -Ivovos1 - Ivovos2 - Ia.vovo
    einsum('jb,biaj->ia', L1aold, ITvovos, out=L1a, alpha=fac)
    einsum('djcb,ck->djbk', Ivovvs, T1aold, out=ITvovos, alpha=-1.0)
    tempaa = einsum('ikad,djbk->ijab', L2aaold, ITvovos)
    tempab = einsum('kjdb,diak->ijab', L2abold, ITvovos)
    del ITvovos
    ITVOVOs = -IVOVOs1 - IVOVOs2 - Ib.vovo
    einsum('jb,biaj->ia', L1bold, ITVOVOs, out=L1b, alpha=fac)
    einsum('djcb,ck->djbk', IVOVVs, T1bold, out=ITVOVOs, alpha=-1.0)
    einsum('ikad,djbk->ijab', L2abold, ITVOVOs, out=tempab)
    tempbb = einsum('ikad,djbk->ijab', L2bbold, ITVOVOs)
    del ITVOVOs
    ITvOVos = -IvOVos1 - IvOVos2 + tr(Iabab.voov, (0, 1, 3, 2))
    einsum('jb,biaj->ia', L1aold, ITvOVos, out=L1b, alpha=fac)
    einsum('djcb,ck->djbk', IvOvVs, T1aold, out=ITvOVos, alpha=-1.0)
    einsum('ikad,djbk->ijab', L2aaold, ITvOVos, out=tempab)
    einsum('kida,djbk->ijab', L2abold, ITvOVos, out=tempbb)
    del ITvOVos
    ITVovOs = -IVovOs1 - IVovOs2 + tr(Iabab.ovvo, (1, 0, 2, 3))
    einsum('jb,biaj->ia', L1bold, ITVovOs, out=L1a, alpha=fac)
    einsum('djcb,ck->djbk', IVoVvs, T1bold, out=ITVovOs, alpha=-1.0)
    einsum('ikad,djbk->ijab', L2abold, ITVovOs, out=tempaa)
    einsum('kjdb,diak->ijab', L2bbold, ITVovOs, out=tempab)
    del ITVovOs
    ITvOvOs = -IvOvOs1 - IvOvOs2 - Iabab.vovo
    einsum('djcb,ck->djbk', IvOVvs, T1bold, out=ITvOvOs, alpha=-1.0)
    einsum('ikdb,djak->ijab', L2abold, ITvOvOs, out=tempab)
    del ITvOvOs
    ITVoVos = -IVoVos1 - IVoVos2 - tr(Iabab.ovov, (1, 0, 3, 2))
    einsum('djcb,ck->djbk', IVovVs, T1aold, out=ITVoVos, alpha=-1.0)
    einsum('kjad,dibk->ijab', L2abold, ITVoVos, out=tempab)
    del ITVoVos
    tempaa += tr(tempaa, (1, 0, 3, 2))\
        - tr(tempaa, (0, 1, 3, 2))\
        - tr(tempaa, (1, 0, 2, 3))
    tempbb += tr(tempbb, (1, 0, 3, 2))\
        - tr(tempbb, (0, 1, 3, 2))\
        - tr(tempbb, (1, 0, 2, 3))
    L2aa += fac*tempaa
    L2ab += fac*tempab
    L2bb += fac*tempbb

    # VVVV
    ITvvvvs = einsum('dkab,ck->cdab', Ia.vovv, T1aold)\
        + 0.5*einsum('klab,cdkl->cdab', Ia.oovv, TTempaa)\
        + 0.5*Ia.vvvv
    einsum('ijcd,cdab->ijab', L2aaold, ITvvvvs, out=L2aa, alpha=fac)
    del ITvvvvs
    ITVVVVs = einsum('dkab,ck->cdab', Ib.vovv, T1bold)\
        + 0.5*einsum('klab,cdkl->cdab', Ib.oovv, TTempbb)\
        + 0.5*Ib.vvvv
    einsum('ijcd,cdab->ijab', L2bbold, ITVVVVs, out=L2bb, alpha=fac)
    del ITVVVVs
    ITvVvVs = -einsum('kdab,ck->cdab', Iabab.ovvv, T1aold)
    einsum('klab,cdkl->cdab', Iabab.oovv, TTempab, out=ITvVvVs, alpha=0.5)
    einsum('lkab,cdlk->cdab', Iabab.oovv, T2abold, out=ITvVvVs, alpha=0.25)
    ITvVvVs += 0.5*Iabab.vvvv
    einsum('ijcd,cdab->ijab', L2abold, ITvVvVs, out=L2ab, alpha=fac)
    del ITvVvVs
    ITVvvVs = einsum('dkab,ck->cdab', Iabab.vovv, T1bold)
    einsum('lkab,dclk->cdab', Iabab.oovv, TTempab, out=ITVvvVs, alpha=-0.5)
    einsum('klab,dckl->cdab', Iabab.oovv, T2abold, out=ITVvvVs, alpha=-0.25)
    ITVvvVs -= 0.5*tr(Iabab.vvvv, (1, 0, 2, 3))
    einsum('ijdc,cdab->ijab', L2abold, ITVvvVs, out=L2ab, alpha=-fac)
    del ITVvvVs

    # OOOO
    IToooos = einsum('ijlc,ck->ijkl', Ia.ooov, T1aold)\
        - 0.5*einsum('ijcd,cdkl->ijkl', Ia.oovv, TTempaa)\
        - 0.5*Ia.oooo
    einsum('klab,ijkl->ijab', L2aaold, IToooos, out=L2aa, alpha=-fac)
    del IToooos
    ITOOOOs = einsum('ijlc,ck->ijkl', Ib.ooov, T1bold)\
        - 0.5*einsum('ijcd,cdkl->ijkl', Ib.oovv, TTempbb)\
        - 0.5*Ib.oooo
    einsum('klab,ijkl->ijab', L2bbold, ITOOOOs, out=L2bb, alpha=-fac)
    del ITOOOOs
    IToOoOs = -einsum('ijcl,ck->ijkl', Iabab.oovo, T1aold)\
        - 0.5*einsum('ijcd,cdkl->ijkl', Iabab.oovv, TTempab)\
        - 0.25*einsum('ijdc,dckl->ijkl', Iabab.oovv, T2abold)
    IToOoOs += - 0.5*Iabab.oooo
    einsum('klab,ijkl->ijab', L2abold, IToOoOs, out=L2ab, alpha=-fac)
    del IToOoOs
    IToOOos = einsum('ijlc,ck->ijkl', Iabab.ooov, T1bold)
    einsum('ijdc,dclk->ijkl', Iabab.oovv, TTempab, out=IToOOos, alpha=0.5)
    einsum('ijcd,cdlk->ijkl', Iabab.oovv, T2abold, out=IToOOos, alpha=0.25)
    IToOOos += 0.5*tr(Iabab.oooo, (0, 1, 3, 2))
    einsum('lkab,ijkl->ijab', L2abold, IToOOos, out=L2ab, alpha=fac)
    del IToOOos

    # OOVV
    IToovvs = einsum('ljdb,cdkl->kjcb', Ia.oovv, T2aaold)
    einsum('jlbd,cdkl->kjcb', Iabab.oovv, T2abold, out=IToovvs)
    tempaa = einsum('ikac,kjcb->ijab', L2aaold, IToovvs)
    tempab = einsum('kjcb,kica->ijab', L2abold, IToovvs)
    del IToovvs
    ITOOVVs = einsum('ljdb,cdkl->kjcb', Ib.oovv, T2bbold)
    einsum('ljdb,dclk->kjcb', Iabab.oovv, T2abold, out=ITOOVVs)
    tempbb = einsum('ikac,kjcb->ijab', L2bbold, ITOOVVs)
    einsum('ikac,kjcb->ijab', L2abold, ITOOVVs, out=tempab)
    del ITOOVVs
    IToOvVs = einsum('ljdb,cdkl->kjcb', Iabab.oovv, T2aaold)
    einsum('ljdb,cdkl->kjcb', Ib.oovv, T2abold, out=IToOvVs)
    einsum('kica,kjcb->ijab', L2abold, IToOvVs, out=tempbb)
    einsum('ikac,kjcb->ijab', L2aaold, IToOvVs, out=tempab)
    del IToOvVs
    ITOoVvs = einsum('ljdb,dclk->kjcb', Ia.oovv, T2abold)
    einsum('jlbd,cdkl->kjcb', Iabab.oovv, T2bbold, out=ITOoVvs)
    einsum('ikac,kjcb->ijab', L2abold, ITOoVvs, out=tempaa)
    einsum('kjcb,kica->ijab', L2bbold, ITOoVvs, out=tempab)
    del ITOoVvs
    ITOOvvs = einsum('ljbd,cdlk->kjcb', Iabab.oovv, T2abold)
    einsum('ikcb,kjca->ijab', L2abold, ITOOvvs, out=tempab)
    del ITOOvvs
    ITooVVs = einsum('jldb,dckl->kjcb', Iabab.oovv, T2abold)
    einsum('kjac,kicb->ijab', L2abold, ITooVVs, out=tempab)
    del ITooVVs
    tempaa += tr(tempaa, (1, 0, 3, 2))\
        - tr(tempaa, (0, 1, 3, 2))\
        - tr(tempaa, (1, 0, 2, 3))
    tempbb += tr(tempbb, (1, 0, 3, 2))\
        - tr(tempbb, (0, 1, 3, 2))\
        - tr(tempbb, (1, 0, 2, 3))
    L2aa += fac*tempaa
    L2ab += fac*tempab
    L2bb += fac*tempbb

    # LT terms
    Lt1a = einsum('jkbd,bcjk->cd', L2aaold, T2aaold)
    einsum('kjdb,cbkj->cd', L2abold, T2abold, out=Lt1a)
    einsum('jkdb,cbjk->cd', L2abold, T2abold, out=Lt1a)
    einsum('cd,dica->ia', Lt1a, Ia.vovv, out=L1a, alpha=0.5*fac)
    einsum('cd,dica->ia', Lt1a, Iabab.vovv, out=L1b, alpha=0.5*fac)
    einsum('db,bida->ia', Lt1a, Ivovvs, out=L1a, alpha=-0.5*fac)
    einsum('db,bida->ia', Lt1a, IvOvVs, out=L1b, alpha=-0.5*fac)

    Lt1b = einsum('jkbd,bcjk->cd', L2bbold, T2bbold)
    einsum('jkbd,bcjk->cd', L2abold, T2abold, out=Lt1b)
    einsum('kjbd,bckj->cd', L2abold, T2abold, out=Lt1b)
    einsum('cd,idac->ia', Lt1b, Iabab.ovvv, out=L1a, alpha=0.5*fac)
    einsum('cd,dica->ia', Lt1b, Ib.vovv, out=L1b, alpha=0.5*fac)
    einsum('db,bida->ia', Lt1b, IVoVvs, out=L1a, alpha=-0.5*fac)
    einsum('db,bida->ia', Lt1b, IVOVVs, out=L1b, alpha=-0.5*fac)

    Lt2a = einsum('jlbc,bcjk->lk', L2aaold, T2aaold)
    einsum('ljcb,cbkj->lk', L2abold, T2abold, out=Lt2a)
    einsum('ljbc,bckj->lk', L2abold, T2abold, out=Lt2a)
    einsum('lk,kila->ia', Lt2a, Ia.ooov, out=L1a, alpha=-0.5*fac)
    einsum('lk,kila->ia', Lt2a, Iabab.ooov, out=L1b, alpha=-0.5*fac)
    einsum('jl,lija->ia', Lt2a, Iooovs, out=L1a, alpha=-0.5*fac)
    einsum('jl,lija->ia', Lt2a, IoOoVs, out=L1b, alpha=-0.5*fac)

    Lt2b = einsum('jlbc,bcjk->lk', L2bbold, T2bbold)
    einsum('jlbc,bcjk->lk', L2abold, T2abold, out=Lt2b)
    einsum('jlcb,cbjk->lk', L2abold, T2abold, out=Lt2b)
    einsum('lk,ikal->ia', Lt2b, Iabab.oovo, out=L1a, alpha=-0.5*fac)
    einsum('lk,kila->ia', Lt2b, Ib.ooov, out=L1b, alpha=-0.5*fac)
    einsum('jl,lija->ia', Lt2b, IOoOvs, out=L1a, alpha=-0.5*fac)
    einsum('jl,lija->ia', Lt2b, IOOOVs, out=L1b, alpha=-0.5*fac)

    tempaa = 0.5*einsum('da,ijdb->ijab', Lt1a, Ia.oovv)
    tempab = 0.5*einsum('da,ijdb->ijab', Lt1a, Iabab.oovv)
    tempaa -= tr(tempaa, (0, 1, 3, 2))
    tempbb = 0.5*einsum('da,ijdb->ijab', Lt1b, Ib.oovv)
    tempbb -= tr(tempbb, (0, 1, 3, 2))
    einsum('db,ijad->ijab', Lt1b, Iabab.oovv, out=tempab, alpha=0.5)
    L2aa -= fac*tempaa
    L2ab -= fac*tempab
    L2bb -= fac*tempbb

    tempaa = 0.5*einsum('il,ljab->ijab', Lt2a, Ia.oovv)
    tempaa -= tr(tempaa, (1, 0, 2, 3))
    tempbb = 0.5*einsum('il,ljab->ijab', Lt2b, Ib.oovv)
    tempbb -= tr(tempbb, (1, 0, 2, 3))
    tempab = 0.5*einsum('il,ljab->ijab', Lt2a, Iabab.oovv)
    einsum('jl,ilab->ijab', Lt2b, Iabab.oovv, out=tempab, alpha=0.5)
    L2aa -= fac*tempaa
    L2ab -= fac*tempab
    L2bb -= fac*tempbb


def uccsd_1rdm_ba(T1a, T1b, T2aa, T2ab, T2bb,
                  L1a, L1b, L2aa, L2ab, L2bb):
    pba_a = einsum('ia,bi->ba', L1a, T1a)
    einsum('kica,cbki->ba', L2aa, T2aa, out=pba_a, alpha=0.5)
    einsum('ikac,bcik->ba', L2ab, T2ab, out=pba_a)

    pba_b = einsum('ia,bi->ba', L1b, T1b)
    einsum('kica,cbki->ba', L2bb, T2bb, out=pba_b, alpha=0.5)
    einsum('kica,cbki->ba', L2ab, T2ab, out=pba_b)
    return pba_a, pba_b


def uccsd_1rdm_ji(T1a, T1b, T2aa, T2ab, T2bb,
                  L1a, L1b, L2aa, L2ab, L2bb):
    pji_a = -einsum('ja,ai->ji', L1a, T1a)
    einsum('kjca,caki->ji', L2aa, T2aa, out=pji_a, alpha=-0.5)
    einsum('jkac,acik->ji', L2ab, T2ab, out=pji_a, alpha=-1.0)

    pji_b = -einsum('ja,ai->ji', L1b, T1b)
    einsum('kjca,caki->ji', L2bb, T2bb, out=pji_b, alpha=-0.5)
    einsum('kjca,caki->ji', L2ab, T2ab, out=pji_b, alpha=-1.0)

    return pji_a, pji_b


def uccsd_1rdm_ai(T1a, T1b, T2aa, T2ab, T2bb,
                  L1a, L1b, L2aa, L2ab, L2bb, tfac=1.0):
    T2tempaa = T2aa - einsum('bi,aj->baji', T1a, T1a)
    T2tempbb = T2bb - einsum('bi,aj->baji', T1b, T1b)
    T2tempab = T2ab

    pai_a = tfac*T1a
    einsum('jb,baji->ai', L1a, T2tempaa, out=pai_a)
    einsum('jb,abij->ai', L1b, T2tempab, out=pai_a)

    Pac_a = 0.5*einsum('kjcb,abkj->ac', L2aa, T2aa)
    einsum('kjcb,abkj->ac', L2ab, T2ab, out=Pac_a)
    einsum('ac,ci->ai', Pac_a, T1a, out=pai_a, alpha=-1.0)

    Pik_a = 0.5*einsum('kjcb,cbij->ik', L2aa, T2aa)
    einsum('kjcb,cbij->ik', L2ab, T2ab, out=Pik_a)
    einsum('ik,ak->ai', Pik_a, T1a, out=pai_a, alpha=-1.0)

    pai_b = tfac*T1b
    einsum('jb,baji->ai', L1b, T2tempbb, out=pai_b)
    einsum('jb,baji->ai', L1a, T2tempab, out=pai_b)

    Pac_b = 0.5*einsum('kjcb,abkj->ac', L2bb, T2bb)
    einsum('jkbc,bajk->ac', L2ab, T2ab, out=Pac_b)
    einsum('ac,ci->ai', Pac_b, T1b, out=pai_b, alpha=-1.0)

    Pik_b = 0.5*einsum('kjcb,cbij->ik', L2bb, T2bb)
    einsum('jkbc,bcji->ik', L2ab, T2ab, out=Pik_b)
    einsum('ik,ak->ai', Pik_b, T1b, out=pai_b, alpha=-1.0)
    return pai_a, pai_b


def uccsd_2rdm_cdab(T1a, T1b, T2aa, T2ab, T2bb,
                    L1a, L1b, L2aa, L2ab, L2bb):
    T2tempaa = T2aa + einsum('ci,dj->cdij', T1a, T1a)
    T2tempbb = T2bb + einsum('ci,dj->cdij', T1b, T1b)
    T2tempab = T2ab + einsum('ci,dj->cdij', T1a, T1b)
    einsum('di,cj->cdij', T1a, T1a, out=T2tempaa, alpha=-1.0)
    einsum('di,cj->cdij', T1b, T1b, out=T2tempbb, alpha=-1.0)
    Pcdab = 0.5*einsum('ijab,cdij->cdab', L2aa, T2tempaa)
    PCDAB = 0.5*einsum('ijab,cdij->cdab', L2bb, T2tempbb)
    PcDaB = einsum('ijab,cdij->cdab', L2ab, T2tempab)
    return Pcdab, PCDAB, PcDaB


def uccsd_2rdm_ciab(T1a, T1b, T2aa, T2ab, T2bb,
                    L1a, L1b, L2aa, L2ab, L2bb):
    Pciab = einsum('jiab,cj->ciab', L2aa, T1a)
    PCIAB = einsum('jiab,cj->ciab', L2bb, T1b)
    PcIaB = einsum('jiab,cj->ciab', L2ab, T1a)
    PCiAb = einsum('ijba,cj->ciab', L2ab, T1b)

    return Pciab, PCIAB, PcIaB, PCiAb


def uccsd_2rdm_bcai(T1a, T1b, T2aa, T2ab, T2bb,
                    L1a, L1b, L2aa, L2ab, L2bb):
    T2tempaa = T2aa + einsum('ci,dj->cdij', T1a, T1a)
    T2tempab = T2ab + einsum('ci,dj->cdij', T1a, T1b)
    T2tempbb = T2bb + einsum('ci,dj->cdij', T1b, T1b)
    einsum('di,cj->cdij', T1a, T1a, out=T2tempaa, alpha=-1.0)
    einsum('di,cj->cdij', T1b, T1b, out=T2tempbb, alpha=-1.0)
    Pbcai = einsum('ja,bcji->bcai', L1a, T2tempaa)
    PbCaI = einsum('ja,bCjI->bCaI', L1a, T2tempab)
    PBcAi = einsum('JA,cBiJ->BcAi', L1b, T2tempab)
    PBCAI = einsum('ja,bcji->bcai', L1b, T2tempbb)

    LTba = einsum('jlad,bdjl->ba', L2aa, T2aa)
    einsum('jLaD,bDjL->ba', L2ab, T2ab, out=LTba, alpha=2.0)
    LTBA = einsum('jlad,bdjl->ba', L2bb, T2bb)
    einsum('lJdA,dBlJ->BA', L2ab, T2ab, out=LTBA, alpha=2.0)
    einsum('ba,ci->bcai', LTba, T1a, out=Pbcai, alpha=0.5)
    einsum('ca,bi->bcai', LTba, T1a, out=Pbcai, alpha=-0.5)

    einsum('ba,ci->bcai', LTBA, T1b, out=PBCAI, alpha=0.5)
    einsum('ca,bi->bcai', LTBA, T1b, out=PBCAI, alpha=-0.5)

    einsum('ba,CI->bCaI', LTba, T1b, out=PbCaI, alpha=0.5)

    einsum('BA,ci->BcAi', LTBA, T1a, out=PBcAi, alpha=0.5)

    LTtempaa = einsum('jkad,cdik->jcai', L2aa, T2aa)
    einsum('jKaD,cDiK->jcai', L2ab, T2ab, out=LTtempaa)
    LTtempbb = einsum('jkad,cdik->jcai', L2bb, T2bb)
    einsum('kJdA,dCkI->JCAI', L2ab, T2ab, out=LTtempbb)
    LTtempab1 = einsum('jkad,dCkI->jCaI', L2aa, T2ab)
    einsum('jKaD,CDIK->jCaI', L2ab, T2bb, out=LTtempab1)
    LTtempab2 = einsum('kJaD,cDkI->JcaI', L2ab, T2ab)
    LTtempab3 = einsum('kJdA,cdik->JcAi', L2ab, T2aa)
    einsum('JKAD,cDiK->JcAi', L2bb, T2ab, out=LTtempab3)
    LTtempab4 = einsum('jKdA,dCiK->jCAi', L2ab, T2ab)

    einsum('jcai,bj->bcai', LTtempaa, T1a, out=Pbcai)
    einsum('jbai,cj->bcai', LTtempaa, T1a, out=Pbcai, alpha=-1.0)

    einsum('jcai,bj->bcai', LTtempbb, T1b, out=PBCAI)
    einsum('jbai,cj->bcai', LTtempbb, T1b, out=PBCAI, alpha=-1.0)

    einsum('jCaI,bj->bCaI', LTtempab1, T1a, out=PbCaI)
    einsum('JbaI,CJ->bCaI', LTtempab2, T1b, out=PbCaI, alpha=-1.0)

    einsum('JcAi,BJ->BcAi', LTtempab3, T1b, out=PBcAi)
    einsum('jBAi,cj->BcAi', LTtempab4, T1a, out=PBcAi, alpha=-1.0)

    einsum('kjda,cbkj,di->bcai', L2aa, T2tempaa, T1a, out=Pbcai, alpha=-0.5)
    einsum('jKaD,bCjK,DI->bCaI', L2ab, T2tempab, T1b, out=PbCaI, alpha=-1.0)
    einsum('kJdA,cBkJ,di->BcAi', L2ab, T2tempab, T1a, out=PBcAi, alpha=-1.0)
    einsum('kjda,cbkj,di->bcai', L2bb, T2tempbb, T1b, out=PBCAI, alpha=-0.5)
    return Pbcai, PBCAI, PbCaI, PBcAi


def uccsd_2rdm_bjai(T1a, T1b, T2aa, T2ab, T2bb,
                    L1a, L1b, L2aa, L2ab, L2bb):
    Pbjai = -einsum('bi,ja->bjai', T1a, L1a)
    PbJAi = -einsum('bi,ja->bjai', T1a, L1b)
    PBjaI = -einsum('bi,ja->bjai', T1b, L1a)
    PBJAI = -einsum('bi,ja->bjai', T1b, L1b)
    T2tempaa = T2aa + einsum('bk,ci->bcki', T1a, T1a)
    T2tempab = T2ab + einsum('bk,ci->bcki', T1a, T1b)
    T2tempbb = T2bb + einsum('bk,ci->bcki', T1b, T1b)
    einsum('kjac,bcki->bjai', L2aa, T2tempaa, out=Pbjai, alpha=-1.0)
    einsum('jKaC,bCiK->bjai', L2ab, T2ab, out=Pbjai, alpha=-1.0)

    PbJaI = -einsum('kJaC,bCkI->bJaI', L2ab, T2tempab)

    einsum('kJcA,bcki->bJAi', L2ab, T2tempaa, out=PbJAi)
    einsum('KJAC,bCiK->bJAi', L2bb, T2ab, out=PbJAi)

    einsum('kjac,cBkI->BjaI', L2aa, T2ab, out=PBjaI)
    einsum('jKaC,BCKI->BjaI', L2ab, T2tempbb, out=PBjaI)

    PBjAi = -einsum('jKcA,cBiK->BjAi', L2ab, T2tempab)

    einsum('kjac,bcki->bjai', L2bb, T2tempbb, out=PBJAI, alpha=-1.0)
    einsum('kJcA,cBkI->BJAI', L2ab, T2ab, out=PBJAI, alpha=-1.0)
    return Pbjai, PBJAI, PbJaI, PbJAi, PBjaI, PBjAi


def uccsd_2rdm_abij(T1a, T1b, T2aa, T2ab, T2bb,
                    L1a, L1b, L2aa, L2ab, L2bb, tfac=1.0):

    Pabij = tfac*T2aa.copy()
    PaBiJ = tfac*T2ab.copy()
    PABIJ = tfac*T2bb.copy()
    einsum('ai,bj->abij', T1a, T1a, out=Pabij, alpha=tfac)
    einsum('aj,bi->abij', T1a, T1a, out=Pabij, alpha=-tfac)
    einsum('ai,bj->abij', T1b, T1b, out=PABIJ, alpha=tfac)
    einsum('aj,bi->abij', T1b, T1b, out=PABIJ, alpha=-tfac)
    einsum('ai,bj->abij', T1a, T1b, out=PaBiJ, alpha=tfac)

    LTki = einsum('kc,ci->ki', L1a, T1a)
    LTKI = einsum('KC,CI->KI', L1b, T1b)
    tmpaa = -einsum('ki,abkj->abij', LTki, T2aa)
    tmpbb = -einsum('ki,abkj->abij', LTKI, T2bb)
    tmpab = -einsum('ki,aBkJ->aBiJ', LTki, T2ab)
    einsum('KJ,aBiK->aBiJ', LTKI, T2ab, out=tmpab, alpha=-1.0)
    Pabij += tmpaa - tr(tmpaa, (0, 1, 3, 2))
    PABIJ += tmpbb - tr(tmpbb, (0, 1, 3, 2))
    PaBiJ += tmpab

    LTac = einsum('kc,ak->ac', L1a, T1a)
    LTAC = einsum('kc,ak->ac', L1b, T1b)
    tmpaa = -einsum('ac,cbij->abij', LTac, T2aa)
    tmpbb = -einsum('ac,cbij->abij', LTAC, T2bb)
    tmpab = -einsum('ac,cBiJ->aBiJ', LTac, T2ab)
    einsum('BC,aCiJ->aBiJ', LTAC, T2ab, out=tmpab, alpha=-1.0)
    Pabij += tmpaa - tr(tmpaa, (1, 0, 2, 3))
    PABIJ += tmpbb - tr(tmpbb, (1, 0, 2, 3))
    PaBiJ += tmpab

    T2tempaa = T2aa - einsum('bk,cj->bcjk', T1a, T1a)
    T2tempbb = T2bb - einsum('bk,cj->bcjk', T1b, T1b)
    LTbj = einsum('kc,bcjk->bj', L1a, T2tempaa)
    einsum('KC,bCjK->bj', L1b, T2ab, out=LTbj)
    LTBJ = einsum('kc,bcjk->bj', L1b, T2tempbb)
    einsum('kc,cBkJ->BJ', L1a, T2ab, out=LTBJ)
    einsum('ai,bj->abij', LTbj, T1a, out=Pabij)
    einsum('aj,bi->abij', LTbj, T1a, out=Pabij, alpha=-1.0)
    einsum('bi,aj->abij', LTbj, T1a, out=Pabij, alpha=-1.0)
    einsum('bj,ai->abij', LTbj, T1a, out=Pabij)
    einsum('ai,bj->abij', LTBJ, T1b, out=PABIJ)
    einsum('aj,bi->abij', LTBJ, T1b, out=PABIJ, alpha=-1.0)
    einsum('bi,aj->abij', LTBJ, T1b, out=PABIJ, alpha=-1.0)
    einsum('bj,ai->abij', LTBJ, T1b, out=PABIJ)
    einsum('ai,BJ->aBiJ', LTbj, T1b, out=PaBiJ)
    einsum('BJ,ai->aBiJ', LTBJ, T1a, out=PaBiJ)

    LToo = einsum('klcd,cdij->klij', L2aa, T2aa)
    LToO = einsum('kLcD,cDiJ->kLiJ', L2ab, T2ab)
    LTOO = einsum('klcd,cdij->klij', L2bb, T2bb)
    einsum('klij,abkl->abij', LToo, T2aa, out=Pabij, alpha=0.25)
    einsum('klij,abkl->abij', LTOO, T2bb, out=PABIJ, alpha=0.25)
    einsum('kLiJ,aBkL->aBiJ', LToO, T2ab, out=PaBiJ)

    LTlida = einsum('klcd,caki->lida', L2aa, T2aa)
    einsum('lKdC,aCiK->lida', L2ab, T2ab, out=LTlida)
    LTLIDA = einsum('klcd,caki->lida', L2bb, T2bb)
    einsum('kLcD,cAkI->LIDA', L2ab, T2ab, out=LTLIDA)

    LTLIda = einsum('kLdC,aCkI->LIda', L2ab, T2ab)
    LTliDA = einsum('lKcD,cAiK->liDA', L2ab, T2ab)
    LTlIdA = einsum('klcd,cAkI->lIdA', L2aa, T2ab)
    einsum('lKdC,CAKI->lIdA', L2ab, T2bb, out=LTlIdA)
    LTLiDa = einsum('kLcD,caki->LiDa', L2ab, T2aa)
    einsum('KLCD,aCiK->LiDa', L2bb, T2ab, out=LTLiDa)

    tmpaa = 0.5*einsum('lida,bdjl->abij', LTlida, T2aa)
    einsum('LiDa,bDjL->abij', LTLiDa, T2ab, out=tmpaa, alpha=0.5)
    tmpbb = 0.5*einsum('lida,bdjl->abij', LTLIDA, T2bb)
    einsum('lIdA,dBlJ->ABIJ', LTlIdA, T2ab, out=tmpbb, alpha=0.5)

    tmpab = 0.5*einsum('lida,dBlJ->aBiJ', LTlida, T2ab)
    einsum('LiDa,BDJL->aBiJ', LTLiDa, T2bb, out=tmpab, alpha=0.5)
    einsum('LJda,dBiL->aBiJ', LTLIda, T2ab, out=tmpab, alpha=0.5)
    einsum('liDB,aDlJ->aBiJ', LTliDA, T2ab, out=tmpab, alpha=0.5)
    einsum('lJdB,adil->aBiJ', LTlIdA, T2aa, out=tmpab, alpha=0.5)
    einsum('LJDB,aDiL->aBiJ', LTLIDA, T2ab, out=tmpab, alpha=0.5)

    Pabij += tmpaa - tr(tmpaa, (0, 1, 3, 2))
    Pabij += -tr(tmpaa, (1, 0, 2, 3)) + tr(tmpaa, (1, 0, 3, 2))
    PABIJ += tmpbb - tr(tmpbb, (0, 1, 3, 2))
    PABIJ += -tr(tmpbb, (1, 0, 2, 3)) + tr(tmpbb, (1, 0, 3, 2))
    PaBiJ += tmpab

    T2tempaa = T2aa + einsum('cj,ai->acij', T1a, T1a)
    einsum('ci,aj->acij', T1a, T1a, out=T2tempaa, alpha=-1.0)
    T2tempab = T2ab + einsum('cj,ai->acij', T1b, T1a)
    T2tempbb = T2bb + einsum('cj,ai->acij', T1b, T1b)
    einsum('ci,aj->acij', T1b, T1b, out=T2tempbb, alpha=-1.0)
    Lcb = einsum('klcd,bdkl->cb', L2aa, T2aa)
    einsum('kLcD,bDkL->cb', L2ab, T2ab, out=Lcb, alpha=2.0)
    LCB = einsum('klcd,bdkl->cb', L2bb, T2bb)
    einsum('lKdC,dBlK->CB', L2ab, T2ab, out=LCB, alpha=2.0)
    tmpaa = -0.5*einsum('cb,acij->abij', Lcb, T2tempaa)
    tmpbb = -0.5*einsum('cb,acij->abij', LCB, T2tempbb)
    tmpab = -0.5*einsum('CB,aCiJ->aBiJ', LCB, T2tempab)
    einsum('ca,cBiJ->aBiJ', Lcb, T2tempab, out=tmpab, alpha=-0.5)
    Pabij += tmpaa - tr(tmpaa, (1, 0, 2, 3))
    PABIJ += tmpbb - tr(tmpbb, (1, 0, 2, 3))
    PaBiJ += tmpab

    Lkj = einsum('klcd,cdjl->kj', L2aa, T2aa)
    einsum('kLcD,cDjL->kj', L2ab, T2ab, out=Lkj, alpha=2.0)
    LKJ = einsum('klcd,cdjl->kj', L2bb, T2bb)
    einsum('lKdC,dClJ->KJ', L2ab, T2ab, out=LKJ, alpha=2.0)
    tmpaa = -0.5*einsum('kj,abik->abij', Lkj, T2tempaa)
    tmpbb = -0.5*einsum('kj,abik->abij', LKJ, T2tempbb)
    tmpab = -0.5*einsum('KJ,aBiK->aBiJ', LKJ, T2tempab)
    einsum('ki,aBkJ->aBiJ', Lkj, T2tempab, out=tmpab, alpha=-0.5)
    Pabij += tmpaa - tr(tmpaa, (0, 1, 3, 2))
    PABIJ += tmpbb - tr(tmpbb, (0, 1, 3, 2))
    PaBiJ += tmpab

    T2tempaa = T2aa + einsum('ci,dj->cdij', T1a, T1a)
    T2tempab = T2ab + einsum('ci,dj->cdij', T1a, T1b)
    T2tempbb = T2bb + einsum('ci,dj->cdij', T1b, T1b)
    LToo = einsum('klcd,cdij->klij', L2aa, T2tempaa)
    LTOO = einsum('klcd,cdij->klij', L2bb, T2tempbb)
    LToO = einsum('kLcD,cDiJ->kLiJ', L2ab, T2tempab)
    einsum('kLdC,dCiJ->kLiJ', L2ab, T2ab, out=LToO)
    LTOo = -einsum('lKdC,dCiJ->KliJ', L2ab, T2ab)
    einsum('lKcD,cDiJ->KliJ', L2ab, T2tempab, out=LTOo, alpha=-1.0)
    tmpaa = einsum('klij,ak->alij', LToo, T1a)
    tmpaa = 0.25*einsum('alij,bl->abij', tmpaa, T1a)
    tmpbb = einsum('klij,ak->alij', LTOO, T1b)
    tmpbb = 0.25*einsum('alij,bl->abij', tmpbb, T1b)
    tmpab1 = einsum('kLiJ,ak->aLiJ', LToO, T1a)
    tmpab2 = einsum('KliJ,AK->AliJ', LTOo, T1b)
    tmpab = 0.25*einsum('aLiJ,BL->aBiJ', tmpab1, T1b)
    einsum('BliJ,al->aBiJ', tmpab2, T1a, out=tmpab, alpha=-0.25)
    Pabij += tmpaa - tr(tmpaa, (1, 0, 2, 3))
    PABIJ += tmpbb - tr(tmpbb, (1, 0, 2, 3))
    PaBiJ += tmpab

    Looov = einsum('klcd,ci->klid', L2aa, T1a)
    LOOOV = einsum('klcd,ci->klid', L2bb, T1b)
    LoOoV = einsum('kLcD,ci->kLiD', L2ab, T1a)
    LoOOv = -einsum('kLdC,CI->kLId', L2ab, T1b)
    Loooo = einsum('klid,dj->klij', Looov, T1a)
    Loooo -= tr(Loooo, (0, 1, 3, 2))
    LOOOO = einsum('klid,dj->klij', LOOOV, T1b)
    LOOOO -= tr(LOOOO, (0, 1, 3, 2))
    LoOoO = einsum('kLiD,DJ->kLiJ', LoOoV, T1b)
    einsum('kLJd,di->kLiJ', LoOOv, T1a, out=LoOoO, alpha=-1.0)
    einsum('klij,abkl->abij', Loooo, T2tempaa, out=Pabij, alpha=0.25)
    einsum('klij,abkl->abij', LOOOO, T2tempbb, out=PABIJ, alpha=0.25)
    einsum('kLiJ,aBkL->aBiJ', LoOoO, T2tempab, out=PaBiJ, alpha=0.25)
    einsum('lKiJ,aBlK->aBiJ', LoOoO, T2ab, out=PaBiJ, alpha=0.25)

    Lalid = einsum('klcd,ak,ci->alid', L2aa, T1a, T1a)
    LALID = einsum('klcd,ak,ci->alid', L2bb, T1b, T1b)
    LaLiD = einsum('kLcD,ak,ci->aLiD', L2ab, T1a, T1a)
    LAlId = einsum('lKdC,AK,CI->AlId', L2ab, T1b, T1b)
    LaLId = -einsum('kLdC,ak,CI->aLId', L2ab, T1a, T1b)
    LAliD = -einsum('lKcD,AK,ci->AliD', L2ab, T1b, T1a)
    tmpaa = einsum('alid,bdjl->abij', Lalid, T2aa)
    einsum('aLiD,bDjL->abij', LaLiD, T2ab, out=tmpaa)
    tmpbb = einsum('alid,bdjl->abij', LALID, T2bb)
    einsum('AlId,dBlJ->ABIJ', LAlId, T2ab, out=tmpbb)

    tmpab = einsum('alid,dBlJ->aBiJ', Lalid, T2ab)
    einsum('aLiD,BDJL->aBiJ', LaLiD, T2bb, out=tmpab)
    einsum('aLJd,dBiL->aBiJ', LaLId, T2ab, out=tmpab)
    einsum('BliD,aDlJ->aBiJ', LAliD, T2ab, out=tmpab)
    einsum('BlJd,adil->aBiJ', LAlId, T2aa, out=tmpab)
    einsum('BLJD,aDiL->aBiJ', LALID, T2ab, out=tmpab)

    Pabij -= tmpaa
    Pabij += tr(tmpaa, (0, 1, 3, 2)) + tr(tmpaa, (1, 0, 2, 3))
    Pabij -= tr(tmpaa, (1, 0, 3, 2))
    PABIJ -= tmpbb
    PABIJ += tr(tmpbb, (0, 1, 3, 2)) + tr(tmpbb, (1, 0, 2, 3))
    PABIJ -= tr(tmpbb, (1, 0, 3, 2))
    PaBiJ -= tmpab
    return Pabij, PABIJ, PaBiJ


def uccsd_2rdm_jkai(T1a, T1b, T2aa, T2ab, T2bb,
                    L1a, L1b, L2aa, L2ab, L2bb):
    Pjkai = -einsum('jkab,bi->jkai', L2aa, T1a)
    PjKaI = -einsum('jkab,bi->jkai', L2ab, T1b)
    PJkAi = -einsum('kJbA,bi->JkAi', L2ab, T1a)
    PJKAI = -einsum('jkab,bi->jkai', L2bb, T1b)
    return Pjkai, PJKAI, PjKaI, PJkAi


def uccsd_2rdm_kaij(T1a, T1b, T2aa, T2ab, T2bb,
                    L1a, L1b, L2aa, L2ab, L2bb):

    T2tempaa = T2aa + einsum('ci,dj->cdij', T1a, T1a)
    T2tempab = T2ab + einsum('ci,dj->cdij', T1a, T1b)
    T2tempbb = T2bb + einsum('ci,dj->cdij', T1b, T1b)
    einsum('di,cj->cdij', T1a, T1a, out=T2tempaa, alpha=-1.0)
    einsum('di,cj->cdij', T1b, T1b, out=T2tempbb, alpha=-1.0)
    Pkaij = -einsum('kb,baij->kaij', L1a, T2tempaa)
    PkAiJ = -einsum('kb,bAiJ->kAiJ', L1a, T2tempab)
    PKaIj = -einsum('KB,aBjI->KaIj', L1b, T2tempab)
    PKAIJ = -einsum('kb,baij->kaij', L1b, T2tempbb)

    LToa = einsum('klcd,cdil->ki', L2aa, T2aa)
    einsum('kLcD,cDiL->ki', L2ab, T2ab, out=LToa, alpha=2.0)
    LTob = einsum('klcd,cdil->ki', L2bb, T2bb)
    einsum('lKdC,dClI->KI', L2ab, T2ab, out=LTob, alpha=2.0)
    tmpaa = -0.5*einsum('ki,aj->kaij', LToa, T1a)
    tmpab = -0.5*einsum('ki,AJ->kAiJ', LToa, T1b)
    tmpba = -0.5*einsum('KI,aj->KaIj', LTob, T1a)
    tmpbb = -0.5*einsum('ki,aj->kaij', LTob, T1b)
    Pkaij += tmpaa - tr(tmpaa, (0, 1, 3, 2))
    PkAiJ += tmpab
    PKaIj += tmpba
    PKAIJ += tmpbb - tr(tmpbb, (0, 1, 3, 2))

    Lklid = einsum('klcd,ci->klid', L2aa, T1a)
    LkLiD = einsum('kLcD,ci->kLiD', L2ab, T1a)
    LKlId = einsum('lKdC,CI->KlId', L2ab, T1b)
    LKLID = einsum('klcd,ci->klid', L2bb, T1b)
    LkLId = -einsum('kLdC,CI->kLId', L2ab, T1b)
    LKliD = -einsum('lKcD,ci->KliD', L2ab, T1a)
    tmpaa = -einsum('klid,adjl->kaij', Lklid, T2aa)
    einsum('kLiD,aDjL->kaij', LkLiD, T2ab, out=tmpaa, alpha=-1.0)

    tmpab = -einsum('klid,dAlJ->kAiJ', Lklid, T2ab)
    einsum('kLiD,ADJL->kAiJ', LkLiD, T2bb, out=tmpab, alpha=-1.0)
    einsum('kLJd,dAiL->kAiJ', LkLId, T2ab, out=tmpab, alpha=-1.0)

    tmpba = -einsum('KlId,adjl->KaIj', LKlId, T2aa)
    einsum('KLID,aDjL->KaIj', LKLID, T2ab, out=tmpba, alpha=-1.0)
    einsum('KljD,aDlI->KaIj', LKliD, T2ab, out=tmpba, alpha=-1.0)

    tmpbb = -einsum('klid,adjl->kaij', LKLID, T2bb)
    einsum('KlId,dAlJ->KAIJ', LKlId, T2ab, out=tmpbb, alpha=-1.0)

    Pkaij += tmpaa - tr(tmpaa, (0, 1, 3, 2))
    PkAiJ += tmpab
    PKaIj += tmpba
    PKAIJ += tmpbb - tr(tmpbb, (0, 1, 3, 2))

    einsum('lkdb,dbji,al->kaij', L2aa, T2tempaa, T1a, out=Pkaij, alpha=0.5)
    einsum('kLbD,bDiJ,AL->kAiJ', L2ab, T2tempab, T1b, out=PkAiJ)
    einsum('lKdB,dBjI,al->KaIj', L2ab, T2tempab, T1a, out=PKaIj)
    einsum('lkdb,dbji,al->kaij', L2bb, T2tempbb, T1b, out=PKAIJ, alpha=0.5)
    return Pkaij, PKAIJ, PkAiJ, PKaIj


def uccsd_2rdm_klij(T1a, T1b, T2aa, T2ab, T2bb,
                    L1a, L1b, L2aa, L2ab, L2bb):
    T2tempaa = T2aa + einsum('ci,dj->cdij', T1a, T1a)
    T2tempab = T2ab + einsum('ci,dj->cdij', T1a, T1b)
    T2tempbb = T2bb + einsum('ci,dj->cdij', T1b, T1b)
    einsum('di,cj->cdij', T1a, T1a, out=T2tempaa, alpha=-1.0)
    einsum('di,cj->cdij', T1b, T1b, out=T2tempbb, alpha=-1.0)
    Pklij = 0.5*einsum('klab,abij->klij', L2aa, T2tempaa)
    PkLiJ = einsum('klab,abij->klij', L2ab, T2tempab)
    PKLIJ = 0.5*einsum('klab,abij->klij', L2bb, T2tempbb)
    return Pklij, PKLIJ, PkLiJ
