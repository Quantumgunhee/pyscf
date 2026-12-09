# Spin-orbital (general) CCSD kernels used by pyscf.ftcc: amplitude residual (Stanton-Gauss intermediates),
# Lambda equations and response-density pieces, evaluated at a single imaginary-time point.
#
# Ported from cqcpy (A. F. White), the companion library of kelvin (A. F. White and G. K.-L. Chan,
# J. Chem. Theory Comput. 14, 5690 (2018); J. Chem. Phys. 152, 224104 (2020)). Function bodies are kept
# verbatim; only the module context changed (pyscf.lib.einsum, no external dependencies).
#
# Conventions: F and I are one- and two-electron integral blocks (namedtuples with fields oo, ov, vo, vv and
# vvvv, vvvo, vovv, vvoo, vovo, oovv, vooo, ooov, oooo); T1[a,i], T2[a,b,i,j]; L1[i,a], L2[i,j,a,b].
import numpy
from pyscf import lib
einsum = lib.einsum

def _Stanton(T1, T2, F, I, T1old, T2old, fac=1.0):
    T2A = T2old.copy()
    T2A += 0.5*einsum('ai,bj->abij', T1old, T1old)
    T2A -= 0.5*einsum('bi,aj->abij', T1old, T1old)

    Fvv = F.vv.astype(T1.dtype)
    Fvv -= 0.5*einsum('jb,aj->ab', F.ov, T1old)
    Fvv -= einsum('ajcb,cj->ab', I.vovv, T1old)
    Fvv -= 0.5*einsum('jkbc,acjk->ab', I.oovv, T2A)

    Foo = F.oo.astype(T1.dtype)
    Foo += 0.5*einsum('jb,bi->ji', F.ov, T1old)
    Foo += einsum('jkib,bk->ji', I.ooov, T1old)
    Foo += 0.5*einsum('jkbc,bcik->ji', I.oovv, T2A)
    del T2A

    Fov = F.ov.astype(T1.dtype)
    Fov += einsum('jkbc,ck->jb', I.oovv, T1old)

    T1 += fac*einsum('ab,bi->ai', Fvv, T1old)
    T1 -= fac*einsum('ji,aj->ai', Foo, T1old)
    T1 += fac*einsum('jb,abij->ai', Fov, T2old)
    T1 -= fac*einsum('ajbi,bj->ai', I.vovo, T1old)
    T1 += fac*0.5*einsum('ajbc,bcij->ai', I.vovv, T2old)
    T1 -= fac*0.5*einsum('jkib,abjk->ai', I.ooov, T2old)

    T2B = T2old.copy()
    T2B += einsum('ai,bj->abij', T1old, T1old)
    T2B -= einsum('bi,aj->abij', T1old, T1old)

    Woooo = I.oooo.astype(T2.dtype)
    Woooo += einsum('klic,cj->klij', I.ooov, T1old)
    Woooo -= einsum('kljc,ci->klij', I.ooov, T1old)
    Woooo += 0.25*einsum('klcd,cdij->klij', I.oovv, T2B)
    T2 += fac*0.5*einsum('klij,abkl->abij', Woooo, T2B)
    del Woooo

    Wvvvv = I.vvvv.astype(T2.dtype)
    Wvvvv -= einsum('akcd,bk->abcd', I.vovv, T1old)
    Wvvvv += einsum('bkcd,ak->abcd', I.vovv, T1old)
    Wvvvv += 0.25*einsum('klcd,abkl->abcd', I.oovv, T2B)
    T2 += fac*0.5*einsum('abcd,cdij->abij', Wvvvv, T2B)
    del T2B
    del Wvvvv

    Wovvo = -I.vovo.transpose((1, 0, 2, 3)).astype(T2.dtype)
    Wovvo -= einsum('bkcd,dj->kbcj', I.vovv, T1old)
    Wovvo += einsum('kljc,bl->kbcj', I.ooov, T1old)
    temp = 0.5*T2old + einsum('dj,bl->dbjl', T1old, T1old)
    Wovvo -= einsum('klcd,dbjl->kbcj', I.oovv, temp)
    temp = einsum('kbcj,acik->abij', Wovvo, T2old)
    temp += einsum('bkcj,ci,ak->abij', I.vovo, T1old, T1old)
    T2 += fac*temp
    T2 -= fac*temp.transpose((0, 1, 3, 2))
    T2 -= fac*temp.transpose((1, 0, 2, 3))
    T2 += fac*temp.transpose((1, 0, 3, 2))
    del temp
    del Wovvo

    Ftemp = Fvv - 0.5*einsum('jb,aj->ab', Fov, T1old)
    temp_ab = einsum('bc,acij->abij', Ftemp, T2old)
    temp_ab += einsum('bkij,ak->abij', I.vooo, T1old)
    T2 += fac*temp_ab
    T2 -= fac*temp_ab.transpose((1, 0, 2, 3))
    del temp_ab

    Ftemp = Foo + 0.5*einsum('jb,bi->ji', Fov, T1old)
    temp_ij = -einsum('kj,abik->abij', Ftemp, T2old)
    temp_ij += einsum('abcj,ci->abij', I.vvvo, T1old)
    T2 += fac*temp_ij
    T2 -= fac*temp_ij.transpose((0, 1, 3, 2))


def _LS_TS(L1, I, T1old, fac=1.0):
    L1 += fac*einsum('jiba,bj->ia', I.oovv, T1old)


def _Lambda_opt(L1, L2, F, I, L1old, L2old, T1old, T2old, fac=1.0):

    TTemp = 0.5*T2old + einsum('bj,ck->bcjk', T1old, T1old)
    IvovoT1 = einsum('aibc,ck->aibk', I.vovv, T1old)
    IvovoT2 = einsum('bj,jika->biak', T1old, I.ooov)
    IooovT = einsum('ikbc,bj->ikjc', I.oovv, T1old)
    IvovvT = einsum('ck,kiab->ciab', T1old, I.oovv)
    IovT = einsum('ikac,ck->ia', I.oovv, T1old)

    # OO
    IToo = einsum('ib,bj->ij', F.ov, T1old) + F.oo\
        + einsum('ikbc,bcjk->ij', I.oovv, TTemp)\
        + einsum('ijkb,bj->ik', I.ooov, T1old)
    L1 -= fac*einsum('ja,ij->ia', L1old, IToo)

    temp = fac*einsum('ikab,jk->ijab', L2old, IToo)
    L2 -= temp
    L2 += temp.transpose((1, 0, 2, 3))
    del IToo
    del temp

    # VV
    ITvv = einsum('ja,bj->ba', F.ov, T1old) - F.vv\
        - einsum('bkac,ck->ba', I.vovv, T1old)\
        + einsum('jkac,bcjk->ba', I.oovv, TTemp)
    L1 -= fac*einsum('ib,ba->ia', L1old, ITvv)

    temp = fac*einsum('ijac,cb->ijab', L2old, ITvv)
    L2 -= temp
    L2 += temp.transpose((0, 1, 3, 2))
    del ITvv
    del temp

    # VOVO
    ITvovo = -IvovoT1 - IvovoT2 - I.vovo
    L1 += fac*einsum('jb,biaj->ia', L1old, ITvovo)
    del ITvovo

    # OOVV
    IToovv = einsum('kica,bcjk->ijab', I.oovv, T2old)\
        - einsum('ciba,bj->ijac', IvovvT, T1old)
    L1 += fac*einsum('jb,ijab->ia', L1old, IToovv)
    del IToovv

    # VOOO
    ITvooo = einsum('cibk,bj->cijk', I.vovo, T1old) + 0.5*I.vooo\
        + 0.5*einsum('ic,bcjk->bijk', F.ov, T2old)\
        + 0.5*einsum('ijkl,bj->bikl', I.oooo, T1old)\
        + einsum('kilc,bcjk->bilj', I.ooov, T2old)\
        - einsum('bicl,ck->bilk', IvovoT2, T1old)\
        + 0.5*einsum('dibc,bcjk->dijk', I.vovv, TTemp)\
        + 0.5*einsum('id,cdkl->cikl', IovT, T2old)\
        - einsum('ikjc,cdkl->dijl', IooovT, T2old)\
        - 0.5*einsum('bicd,cdkl->bikl', IvovvT, TTemp)
    L1 += fac*einsum('jkab,bijk->ia', L2old, ITvooo)
    del ITvooo

    # VVVO
    ITvvvo = einsum('cjak,bj->cbak', I.vovo, T1old) - 0.5*I.vvvo\
        - 0.5*einsum('ka,bcjk->bcaj', F.ov, T2old)\
        - 0.5*einsum('cdab,bj->cdaj', I.vvvv, T1old)\
        - einsum('dkca,bcjk->bdaj', I.vovv, T2old)\
        - einsum('djak,bj->bdak', IvovoT1, T1old)\
        + 0.5*einsum('jkla,bcjk->bcal', I.ooov, TTemp)\
        - 0.5*einsum('la,cdkl->cdak', IovT, T2old)\
        + einsum('bkac,cdkl->bdal', IvovvT, T2old)\
        + 0.5*einsum('klja,cdkl->cdaj', IooovT, TTemp)
    L1 += fac*einsum('ikbc,cbak->ia', L2old, ITvvvo)
    del ITvvvo

    # OV
    ITov = IovT + F.ov
    temp = fac*einsum('jb,ia->ijab', L1old, ITov)
    L2 += temp
    L2 -= temp.transpose((1, 0, 2, 3))
    L2 -= temp.transpose((0, 1, 3, 2))
    L2 += temp.transpose((1, 0, 3, 2))
    del ITov

    # VOVV
    ITvovv = IvovvT - I.vovv
    temp = fac*einsum('ic,cjab->ijab', L1old, ITvovv)
    L2 -= temp
    L2 += temp.transpose((1, 0, 2, 3))
    del ITvovv

    # OOOV
    ITooov = IooovT + I.ooov
    temp = fac*einsum('ka,ijkb->ijab', L1old, ITooov)
    L2 -= temp
    L2 += temp.transpose((0, 1, 3, 2))
    del ITooov

    # VOVO
    ITvovo = - IvovoT1 - IvovoT2 - I.vovo\
        - einsum('djcb,ck->djbk', IvovvT, T1old)
    temp = fac*einsum('ikad,djbk->ijab', L2old, ITvovo)
    L2 += temp
    L2 -= temp.transpose((1, 0, 2, 3))
    L2 -= temp.transpose((0, 1, 3, 2))
    L2 += temp.transpose((1, 0, 3, 2))
    del ITvovo

    # VVVV
    ITvvvv = einsum('dkab,ck->cdab', I.vovv, T1old)\
        + 0.5*einsum('klab,cdkl->cdab', I.oovv, TTemp)\
        + 0.5*I.vvvv
    L2 += fac*einsum('ijcd,cdab->ijab', L2old, ITvvvv)
    del ITvvvv

    # OOOO
    IToooo = einsum('ijlc,ck->ijkl', I.ooov, T1old)\
        - 0.5*einsum('ijcd,cdkl->ijkl', I.oovv, TTemp)\
        - 0.5*I.oooo
    L2 -= fac*einsum('klab,ijkl->ijab', L2old, IToooo)
    del IToooo

    # OOVV
    IToovv = einsum('ljdb,cdkl->kjcb', I.oovv, T2old)
    temp = fac*einsum('ikac,kjcb->ijab', L2old, IToovv)
    L2 += temp
    L2 -= temp.transpose((1, 0, 2, 3))
    L2 -= temp.transpose((0, 1, 3, 2))
    L2 += temp.transpose((1, 0, 3, 2))
    del IToovv

    # LT terms
    Ltemp1 = einsum('jkbd,bcjk->cd', L2old, T2old)
    Ltemp2 = einsum('jlbc,bcjk->lk', L2old, T2old)

    L1 += 0.5*fac*einsum('cd,dica->ia', Ltemp1, I.vovv)

    L1 -= 0.5*fac*einsum('lk,kila->ia', Ltemp2, I.ooov)

    L1 -= 0.5*fac*einsum('db,bida->ia', Ltemp1, IvovvT)

    L1 -= 0.5*fac*einsum('jl,lija->ia', Ltemp2, IooovT)

    temp = 0.5*fac*einsum('da,ijdb->ijab', Ltemp1, I.oovv)
    L2 -= temp
    L2 += temp.transpose((0, 1, 3, 2))

    temp = 0.5*fac*einsum('il,ljab->ijab', Ltemp2, I.oovv)
    L2 -= temp
    L2 += temp.transpose((1, 0, 2, 3))


def ccsd_1rdm_ba(T1, T2, L1, L2):
    pba = einsum('ia,bi->ba', L1, T1) \
        + 0.5*einsum('kica,cbki->ba', L2, T2)
    return pba


def ccsd_1rdm_ji(T1, T2, L1, L2):
    pji = -einsum('ja,ai->ji', L1, T1) \
        - 0.5*einsum('kjca,caki->ji', L2, T2)
    return pji


def ccsd_1rdm_ai_opt(T1, T2, L1, L2, tfac=1.0):
    pai = tfac*T1
    T2temp = T2 - einsum('bi,aj->baji', T1, T1)
    pai += einsum('jb,baji->ai', L1, T2temp)

    Pac = 0.5*einsum('kjcb,abkj->ac', L2, T2)
    pai -= einsum('ac,ci->ai', Pac, T1)

    Pik = 0.5*einsum('kjcb,cbij->ik', L2, T2)
    pai -= einsum('ik,ak->ai', Pik, T1)
    return pai


def ccsd_2rdm_cdab_opt(T1, T2, L1, L2):
    T2temp = T2 + einsum('ci,dj->cdij', T1, T1)
    T2temp -= einsum('di,cj->cdij', T1, T1)
    Pcdab = 0.5*einsum('ijab,cdij->cdab', L2, T2temp)
    return Pcdab


def ccsd_2rdm_ciab(T1, T2, L1, L2):
    Pciab = einsum('jiab,cj->ciab', L2, T1)
    return Pciab


def ccsd_2rdm_bcai_opt(T1, T2, L1, L2):
    T2temp = T2 + einsum('ci,dj->cdij', T1, T1)
    T2temp -= einsum('di,cj->cdij', T1, T1)
    Pbcai = einsum('ja,bcji->bcai', L1, T2temp)

    LTba = einsum('jlad,bdjl->ba', L2, T2)
    Pbcai += 0.5*einsum('ba,ci->bcai', LTba, T1)
    Pbcai -= 0.5*einsum('ca,bi->bcai', LTba, T1)

    LTtemp = einsum('jkad,cdik->jcai', L2, T2)
    Pbcai += einsum('jcai,bj->bcai', LTtemp, T1)
    Pbcai -= einsum('jbai,cj->bcai', LTtemp, T1)

    Pbcai -= 0.5*einsum('kjda,cbkj,di->bcai', L2, T2temp, T1)
    return Pbcai


def ccsd_2rdm_bjai_opt(T1, T2, L1, L2):
    Pbjai = -einsum('ja,bi->bjai', L1, T1)
    T2temp = T2 + einsum('bk,ci->bcki', T1, T1)
    Pbjai -= einsum('kjac,bcki->bjai', L2, T2temp)
    return Pbjai


def ccsd_2rdm_abij_opt(T1, T2, L1, L2, tfac=1.0):
    Pabij = tfac*T2.copy()
    Pabij += tfac*einsum('ai,bj->abij', T1, T1)
    Pabij -= tfac*einsum('aj,bi->abij', T1, T1)

    LTki = einsum('kc,ci->ki', L1, T1)
    tmp = -einsum('ki,abkj->abij', LTki, T2)
    Pabij += tmp - tmp.transpose((0, 1, 3, 2))

    LTac = einsum('kc,ak->ac', L1, T1)
    tmp = -einsum('ac,cbij->abij', LTac, T2)
    Pabij += tmp - tmp.transpose((1, 0, 2, 3))

    T2temp = T2 - einsum('bk,cj->bcjk', T1, T1)
    LTbj = einsum('kc,bcjk->bj', L1, T2temp)
    Pabij += einsum('ai,bj->abij', LTbj, T1)
    Pabij -= einsum('aj,bi->abij', LTbj, T1)
    Pabij -= einsum('bi,aj->abij', LTbj, T1)
    Pabij += einsum('bj,ai->abij', LTbj, T1)

    LToo = einsum('klcd,cdij->klij', L2, T2)
    Pabij += 0.25*einsum('klij,abkl->abij', LToo, T2)

    LTov = einsum('klcd,caki->lida', L2, T2)
    tmp = 0.5*einsum('lida,bdjl->abij', LTov, T2)
    Pabij += tmp - tmp.transpose((0, 1, 3, 2))
    Pabij -= tmp.transpose((1, 0, 2, 3))
    Pabij += tmp.transpose((1, 0, 3, 2))

    T2temp = T2 + einsum('cj,ai->acij', T1, T1) - einsum('ci,aj->acij', T1, T1)
    Lcb = einsum('klcd,bdkl->cb', L2, T2)
    tmp = -0.5*einsum('cb,acij->abij', Lcb, T2temp)
    Pabij += tmp - tmp.transpose((1, 0, 2, 3))

    Lkj = einsum('klcd,cdjl->kj', L2, T2)
    tmp = -0.5*einsum('kj,abik->abij', Lkj, T2temp)
    Pabij += tmp - tmp.transpose((0, 1, 3, 2))

    T2temp = T2 + einsum('ci,dj->cdij', T1, T1)
    LToo = einsum('klcd,cdij->klij', L2, T2temp)
    tmp = einsum('klij,ak->alij', LToo, T1)
    tmp = 0.25*einsum('alij,bl->abij', tmp, T1)
    Pabij += tmp - tmp.transpose((1, 0, 2, 3))

    Looov = einsum('klcd,ci->klid', L2, T1)
    Loooo = einsum('klid,dj->klij', Looov, T1)
    Loooo -= Loooo.transpose((0, 1, 3, 2))
    Pabij += 0.25*einsum('klij,abkl->abij', Loooo, T2temp)

    Lalid = einsum('klcd,ak,ci->alid', L2, T1, T1)
    tmp = einsum('alid,bdjl->abij', Lalid, T2)
    Pabij -= tmp
    Pabij += tmp.transpose((0, 1, 3, 2)) + tmp.transpose((1, 0, 2, 3))
    Pabij -= tmp.transpose((1, 0, 3, 2))
    return Pabij


def ccsd_2rdm_jkai(T1, T2, L1, L2):
    Pjkai = -einsum('jkab,bi->jkai', L2, T1)
    return Pjkai


def ccsd_2rdm_kaij_opt(T1, T2, L1, L2):
    T2temp = T2 + einsum('ci,dj->cdij', T1, T1)
    T2temp -= einsum('di,cj->cdij', T1, T1)
    Pkaij = -einsum('kb,baij->kaij', L1, T2temp)

    LTo = einsum('klcd,cdil->ki', L2, T2)
    tmp = -0.5*einsum('ki,aj->kaij', LTo, T1)
    Pkaij += tmp - tmp.transpose((0, 1, 3, 2))

    Lklid = einsum('klcd,ci->klid', L2, T1)
    tmp = -einsum('klid,adjl->kaij', Lklid, T2)
    Pkaij += tmp - tmp.transpose((0, 1, 3, 2))

    Pkaij += 0.5*einsum('lkdb,dbji,al->kaij', L2, T2temp, T1)
    return Pkaij


def ccsd_2rdm_klij_opt(T1, T2, L1, L2):
    T2temp = T2 + einsum('ci,dj->cdij', T1, T1)
    T2temp -= einsum('di,cj->cdij', T1, T1)
    Pklij = 0.5*einsum('klab,abij->klij', L2, T2temp)
    return Pklij


ccsd_1rdm_ba_opt = ccsd_1rdm_ba
ccsd_1rdm_ji_opt = ccsd_1rdm_ji
ccsd_2rdm_ciab_opt = ccsd_2rdm_ciab
ccsd_2rdm_jkai_opt = ccsd_2rdm_jkai
