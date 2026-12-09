# Spin-adapted (restricted, closed-shell-type) CCSD kernels used by pyscf.ftcc for spin-unpolarized references:
# amplitude residual (Stanton-Gauss intermediates), Lambda equations and response-density pieces, evaluated on a
# block of imaginary-time nodes.
# Amplitudes: T1 = T1(alpha), T2 = T2(alpha beta), likewise L1, L2; integrals: F the alpha Fock blocks, I the spatial
# (non-antisymmetrized) blocks <pq|rs> with fields vvvv, vvvo, vvov, vovv, ovvv, vvoo, vovo, ovvo, voov, ovov, oovv,
# vooo, ovoo, oovo, ooov, oooo.
#
# Ported from cqcpy (A. F. White), the companion library of kelvin (A. F. White and G. K.-L. Chan,
# J. Chem. Theory Comput. 14, 5690 (2018); J. Chem. Phys. 152, 224104 (2020)). The contraction sequence is
# cqcpy's; the code was transformed mechanically to run on a whole block of grid nodes (pyscf.ftcc._batch), as in
# _gccsd_kernels, and checked element-wise against the per-node original.
import numpy
from pyscf.ftcc._batch import einsum, tr, like, pack, unpack, pmm


def _r_Stanton(T1, T2, F, I, T1old, T2old, fac=1.0):
    # T1 equation
    Fov = like(F.ov, T1)
    Fvv = like(F.vv, T1)
    einsum('jb,aj->ab', F.ov, T1old, out=Fvv, alpha=-0.5)
    Iovvv = 2.0*I.ovvv - tr(I.vovv, (1, 0, 2, 3))
    einsum('jacb,cj->ab', Iovvv, T1old, out=Fvv)
    del Iovvv

    Foo = like(F.oo, T1)
    einsum('jb,bi->ji', F.ov, T1old, out=Foo, alpha=0.5)
    Ioovo = 2.0*I.oovo - tr(I.oovo, (1, 0, 2, 3))
    einsum('kjbi,bk->ji', Ioovo, T1old, out=Foo)
    del Ioovo

    T2temp = 2.0*T2old - tr(T2old, (0, 1, 3, 2))
    Ioovv = 2.0*I.oovv - tr(I.oovv, (1, 0, 2, 3))
    tau2 = T2old + 0.5*einsum('ai,bj->abij', T1old, T1old)
    einsum('jkbc,acjk->ab', Ioovv, tau2, out=Fvv, alpha=-1.0)
    einsum('jkbc,bcik->ji', Ioovv, tau2, out=Foo)
    einsum('kjcb,ck->jb', Ioovv, T1old, out=Fov)
    del Ioovv
    einsum('jb,abij->ai', Fov, T2temp, out=T1, alpha=fac)
    einsum('ab,bi->ai', Fvv, T1old, out=T1, alpha=fac)
    einsum('ji,aj->ai', Foo, T1old, out=T1, alpha=-fac)
    del T2temp

    Iovvo = 2.0*I.ovvo - tr(I.ovov, (0, 1, 3, 2))
    einsum('jabi,bj->ai', Iovvo, T1old, out=T1, alpha=fac)
    del Iovvo
    Ivovv = 2.0*I.vovv - tr(I.vovv, (0, 1, 3, 2))
    einsum('ajbc,bcij->ai', Ivovv, T2old, out=T1, alpha=fac)
    del Ivovv
    Iooov = 2.0*I.ooov - tr(I.oovo, (0, 1, 3, 2))
    einsum('jkib,abjk->ai', Iooov, T2old, out=T1, alpha=-fac)
    del Iooov

    # T2 equation
    tau2 = T2old + einsum('ai,bj->abij', T1old, T1old)
    # ladder terms in the pair-packed basis (pyscf.ftcc._batch.pack): tau2, <kl|cd>, Wo, Wv are pair-symmetric
    tau2p, oovvp = pack(tau2), pack(I.oovv)
    Wo = like(I.oooo, T2)
    tmp = einsum('klic,cj->klij', I.ooov, T1old)
    Wo += tmp + tr(tmp, (1, 0, 3, 2))
    Wop = pack(Wo)
    del Wo
    pmm(oovvp, tau2p, out=Wop, alpha=0.5)                        # 'klcd,cdij->klij'
    unpack(pmm(tau2p, Wop), out=T2, alpha=fac)                   # 'klij,abkl->abij'
    del Wop

    Wv = like(I.vvvv, T2)
    tmp = einsum('akcd,bk->abcd', I.vovv, T1old)
    Wv -= (tmp + tr(tmp, (1, 0, 3, 2)))
    Wvp = pack(Wv)
    del Wv
    pmm(tau2p, oovvp, out=Wvp, alpha=0.5)                        # 'klcd,abkl->abcd'
    unpack(pmm(Wvp, tau2p), out=T2, alpha=fac)                   # 'abcd,cdij->abij'
    del Wvp, tau2p

    temp = -einsum('kbcj,ci,ak->abij', I.ovvo, T1old, T1old)
    temp += tr(temp, (1, 0, 3, 2))
    T2 += fac*temp
    temp = -einsum('akcj,ci,bk->abij', I.vovo, T1old, T1old)
    temp += tr(temp, (1, 0, 3, 2))
    T2 += fac*temp
    del temp

    TTT1 = 0.5*(T2old - tr(T2old, (0, 1, 3, 2)))
    einsum('dj,bl->dbjl', T1old, T1old, out=TTT1)
    TTT2 = 0.5*T2old + einsum('dj,bl->dbjl', T1old, T1old)
    W1 = like(I.ovvo - tr(I.ovov, (0, 1, 3, 2)), T2old)
    einsum('bkcd,dj->kbcj', I.vovv - tr(I.vovv, (0, 1, 3, 2)), T1old, out=W1, alpha=-1.0)
    einsum('kljc,bl->kbcj', I.ooov - tr(I.oovo, (0, 1, 3, 2)), T1old, out=W1)
    einsum('klcd,dbjl->kbcj', I.oovv - tr(I.oovv, (0, 1, 3, 2)), TTT1, out=W1, alpha=-1.0)
    einsum('klcd,bdjl->kbcj', I.oovv, T2old, out=W1, alpha=0.5)

    W2 = like(I.ovvo, T2)
    einsum('kbcd,dj->kbcj', I.ovvv, T1old, out=W2)
    einsum('klcj,bl->kbcj', I.oovo, T1old, out=W2, alpha=-1.0)
    einsum('klcd,dbjl->kbcj', I.oovv, TTT1, out=W2, alpha=-1.0)
    einsum('klcd,dblj->kbcj', I.oovv - tr(I.oovv, (0, 1, 3, 2)), T2old, out=W2, alpha=0.5)
    del TTT1

    W3 = -like(tr(I.ovov, (0, 1, 3, 2)), T2)
    einsum('kbdc,dj->kbcj', I.ovvv, T1old, out=W3, alpha=-1.0)
    einsum('kljc,bl->kbcj', I.ooov, T1old, out=W3)
    einsum('kldc,dbjl->kbcj', I.oovv, TTT2, out=W3)
    del TTT2

    AT = einsum('kbcj,acik->abij', W2, T2old - tr(T2old, (0, 1, 3, 2)))
    einsum('kbcj,acik->abij', W1, T2old, out=AT)
    einsum('kacj,cbik->abij', W3, T2old, out=AT)
    del W1
    del W2
    del W3
    T2 += fac*(AT + tr(AT, (1, 0, 3, 2)))

    einsum('jb,aj->ab', Fov, T1old, out=Fvv, alpha=-0.5)
    AT = einsum('bc,acij->abij', Fvv, T2old)
    einsum('kbij,ak->abij', I.ovoo, T1old, out=AT, alpha=-1.0)
    T2 += fac*(AT + tr(AT, (1, 0, 3, 2)))

    einsum('jb,bi->ji', Fov, T1old, out=Foo, alpha=0.5)
    AT = einsum('kj,abik->abij', Foo, T2old)
    einsum('abcj,ci->abij', I.vvvo, T1old, out=AT, alpha=-1.0)
    T2 -= fac*(AT + tr(AT, (1, 0, 3, 2)))


def _r_LS_TS(L1, I, T1old, fac=1.0):
    einsum('jiba,bj->ia', I.oovv - tr(I.oovv, (0, 1, 3, 2)), T1old, out=L1, alpha=fac)
    einsum('ijab,bj->ia', I.oovv, T1old, out=L1, alpha=fac)


def _rccsd_Lambda_opt(L1, L2, F, I, L1old, L2old, T1old, T2old, fac=1.0):
    T2anti = T2old - tr(T2old, (0, 1, 3, 2))
    L2anti = L2old - tr(L2old, (0, 1, 3, 2))
    TTempaa = 0.5*(T2anti) + einsum('bj,ck->bcjk', T1old, T1old)
    TTempab = 0.5*T2old + einsum('bj,ck->bcjk', T1old, T1old)

    Ivovos1 = einsum('aibc,ck->aibk', I.vovv - tr(I.vovv, (0, 1, 3, 2)), T1old)
    IvOvOs1 = einsum('aibc,ck->aibk', I.vovv, T1old)
    IvOVos1 = -einsum('aicb,ck->aibk', I.vovv, T1old)

    Ivovos2 = einsum('bj,jika->biak', T1old, I.ooov - tr(I.oovo, (0, 1, 3, 2)))
    IvOvOs2 = -einsum('bj,jiak->biak', T1old, I.oovo)
    IvOVos2 = einsum('bj,jika->biak', T1old, I.ooov)

    Toovv = I.oovv - tr(I.oovv, (0, 1, 3, 2))
    Ivovvs = einsum('ck,kiab->ciab', T1old, Toovv)
    IvOvVs = einsum('ck,kiab->ciab', T1old, I.oovv)
    IvOVvs = -einsum('ck,kiba->ciab', T1old, I.oovv)

    Iooovs = einsum('ikbc,bj->ikjc', Toovv, T1old)
    IoOoVs = einsum('ikbc,bj->ikjc', I.oovv, T1old)
    IoOOvs = -einsum('ikcb,bj->ikjc', I.oovv, T1old)

    Iovs = einsum('ikac,ck->ia', 2.0*I.oovv - tr(I.oovv, (0, 1, 3, 2)), T1old)

    # OO
    Iooov = 2.0*I.ooov - tr(I.oovo, (0, 1, 3, 2))
    IToo = einsum('ib,bj->ij', F.ov, T1old) + F.oo
    einsum('ikbc,bcjk->ij', I.oovv - tr(I.oovv, (0, 1, 3, 2)), TTempaa, out=IToo)
    einsum('ikbc,bcjk->ij', I.oovv, TTempab, out=IToo)
    einsum('ikcb,cbjk->ij', I.oovv, T2old, out=IToo, alpha=0.5)
    einsum('ijkb,bj->ik', Iooov, T1old, out=IToo)
    einsum('ja,ij->ia', L1old, IToo, out=L1, alpha=-fac)
    temp = einsum('kjab,ik->ijab', L2old, IToo)
    temp += tr(temp, (1, 0, 3, 2))
    L2 -= fac*temp

    # VV
    Ivovv = 2.0*I.vovv - tr(I.vovv, (0, 1, 3, 2))
    ITvv = einsum('ja,bj->ba', F.ov, T1old) - F.vv\
        - einsum('bkac,ck->ba', Ivovv, T1old)
    einsum('jkac,bcjk->ba', I.oovv - tr(I.oovv, (0, 1, 3, 2)), TTempaa, out=ITvv)
    einsum('jkac,bcjk->ba', I.oovv, TTempab, out=ITvv)
    einsum('kjac,bckj->ba', I.oovv, T2old, out=ITvv, alpha=0.5)
    einsum('ib,ba->ia', L1old, ITvv, out=L1, alpha=-fac)
    temp = einsum('ijcb,ca->ijab', L2old, ITvv)
    temp += tr(temp, (1, 0, 3, 2))
    L2 -= fac*temp

    # OOVV
    IToovvs1 = einsum('kida,bdjk->ijab', I.oovv - tr(I.oovv, (0, 1, 3, 2)), T2anti)
    einsum('ikad,bdjk->ijab', I.oovv, T2old, out=IToovvs1)
    einsum('ciba,bj->ijac', Ivovvs, T1old, out=IToovvs1, alpha=-1.0)
    einsum('kica,cbkj->ijab', I.oovv - tr(I.oovv, (0, 1, 3, 2)), T2old, out=IToovvs1)
    einsum('ikac,bcjk->ijab', I.oovv, T2anti, out=IToovvs1)
    einsum('ciba,bj->ijac', IvOvVs, T1old, out=IToovvs1, alpha=-1.0)
    einsum('jb,ijab->ia', L1old, IToovvs1, out=L1, alpha=fac)
    del IToovvs1

    # VOOO
    ITvooos = einsum('cibk,bj->cijk', I.vovo - tr(I.voov, (0, 1, 3, 2)), T1old)
    ITvooos += 0.5*(I.vooo - tr(I.vooo, (0, 1, 3, 2)))
    einsum('ic,bcjk->bijk', F.ov, T2anti, out=ITvooos, alpha=0.5)
    einsum('ijkl,bj->bikl', I.oooo - tr(I.oooo, (0, 1, 3, 2)), T1old, out=ITvooos, alpha=0.5)
    einsum('kilc,bcjk->bilj', I.ooov - tr(I.oovo, (0, 1, 3, 2)), T2anti, out=ITvooos)
    einsum('iklc,bcjk->bilj', I.ooov, T2old, out=ITvooos, alpha=-1.0)
    einsum('bicl,ck->bilk', Ivovos2, T1old, out=ITvooos, alpha=-1.0)
    einsum('dibc,bcjk->dijk', I.vovv - tr(I.vovv, (0, 1, 3, 2)), TTempaa, out=ITvooos, alpha=0.5)
    einsum('id,cdkl->cikl', Iovs, T2anti, out=ITvooos, alpha=0.5)
    einsum('ikjc,cdkl->dijl', Iooovs, T2anti, out=ITvooos, alpha=-1.0)
    einsum('ikjc,dclk->dijl', IoOoVs, T2old, out=ITvooos, alpha=-1.0)
    einsum('bicd,cdkl->bikl', Ivovvs, TTempaa, out=ITvooos, alpha=-0.5)
    einsum('jkab,bijk->ia', L2old - tr(L2old, (0, 1, 3, 2)), ITvooos, out=L1, alpha=fac)
    del ITvooos

    ITVooOs = -einsum('icbk,bj->cijk', I.ovvo, T1old)
    ITVooOs -= 0.5*tr(I.ovoo, (1, 0, 2, 3))
    einsum('ic,cbjk->bijk', F.ov, T2old, out=ITVooOs, alpha=-0.5)
    einsum('ijkl,bj->bikl', I.oooo, T1old, out=ITVooOs, alpha=0.5)
    einsum('kilc,cbkj->bilj', I.ooov - tr(I.oovo, (0, 1, 3, 2)), T2old, out=ITVooOs)
    einsum('iklc,bcjk->bilj', I.ooov, T2anti, out=ITVooOs, alpha=-1.0)
    einsum('bicl,ck->bilk', IvOvOs2, T1old, out=ITVooOs, alpha=-1.0)
    einsum('idbc,bcjk->dijk', I.ovvv, TTempab, out=ITVooOs, alpha=-0.5)
    einsum('idcb,cbjk->dijk', I.ovvv, T2old, out=ITVooOs, alpha=-0.25)
    einsum('id,dckl->cikl', Iovs, T2old, out=ITVooOs, alpha=-0.5)
    einsum('ikjc,cdkl->dijl', Iooovs, T2old, out=ITVooOs, alpha=-1.0)
    einsum('ikjc,cdkl->dijl', IoOoVs, T2anti, out=ITVooOs, alpha=-1.0)
    einsum('bicd,cdkl->bikl', IvOVvs, TTempab, out=ITVooOs, alpha=-0.5)
    einsum('bicd,dckl->bikl', IvOvVs, T2old, out=ITVooOs, alpha=0.25)
    einsum('jkab,bijk->ia', L2old, ITVooOs, out=L1, alpha=fac)
    del ITVooOs

    ITVoOos = einsum('ickb,bj->cijk', I.ovov, T1old)
    ITVoOos += 0.5*tr(I.ovoo, (1, 0, 3, 2))
    einsum('ic,cbkj->bijk', F.ov, T2old, out=ITVoOos, alpha=0.5)
    einsum('ijlk,bj->bikl', I.oooo, T1old, out=ITVoOos, alpha=-0.5)
    einsum('ikcl,cbjk->bilj', I.oovo, T2old, out=ITVoOos, alpha=-1.0)
    einsum('bicl,ck->bilk', IvOVos2, T1old, out=ITVoOos, alpha=-1.0)
    einsum('idcb,cbkj->dijk', I.ovvv, TTempab, out=ITVoOos, alpha=0.5)
    einsum('idbc,bckj->dijk', I.ovvv, T2old, out=ITVoOos, alpha=0.25)
    einsum('id,dclk->cikl', Iovs, T2old, out=ITVoOos, alpha=0.5)
    einsum('ikjc,cdlk->dijl', IoOOvs, T2old, out=ITVoOos)
    einsum('bicd,dclk->bikl', IvOvVs, TTempab, out=ITVoOos, alpha=-0.5)
    einsum('bicd,cdlk->bikl', IvOVvs, T2old, out=ITVoOos, alpha=0.25)
    einsum('kjab,bijk->ia', L2old, ITVoOos, out=L1, alpha=-fac)
    del ITVoOos

    # VVVO
    ITvvvos = like(-0.5*(I.vvvo - tr(I.vvov, (0, 1, 3, 2))), T2old)
    einsum('cjak,bj->cbak', I.vovo - tr(I.voov, (0, 1, 3, 2)), T1old, out=ITvvvos)
    einsum('ka,bcjk->bcaj', F.ov, T2anti, out=ITvvvos, alpha=-0.5)
    einsum('cdab,bj->cdaj', I.vvvv - tr(I.vvvv, (0, 1, 3, 2)), T1old, out=ITvvvos, alpha=-0.5)
    einsum('dkca,bcjk->bdaj', I.vovv - tr(I.vovv, (0, 1, 3, 2)), T2anti, out=ITvvvos, alpha=-1.0)
    einsum('dkac,bcjk->bdaj', I.vovv, T2old, out=ITvvvos)
    einsum('djak,bj->bdak', Ivovos1, T1old, out=ITvvvos, alpha=-1.0)
    einsum('jkla,bcjk->bcal', I.ooov - tr(I.oovo, (0, 1, 3, 2)), TTempaa, out=ITvvvos, alpha=0.5)
    einsum('la,cdkl->cdak', Iovs, T2anti, out=ITvvvos, alpha=-0.5)
    einsum('bkac,cdkl->bdal', Ivovvs, T2anti, out=ITvvvos)
    einsum('bkac,dclk->bdal', IvOvVs, T2old, out=ITvvvos)
    einsum('klja,cdkl->cdaj', Iooovs, TTempaa, out=ITvvvos, alpha=0.5)
    einsum('ikbc,cbak->ia', L2anti, ITvvvos, out=L1, alpha=fac)
    del ITvvvos

    ITVvvOs = like(0.5*tr(I.vvvo, (1, 0, 2, 3)), T2old)
    einsum('jcak,bj->cbak', I.ovvo, T1old, out=ITVvvOs, alpha=-1.0)
    einsum('ka,cbkj->bcaj', F.ov, T2old, out=ITVvvOs, alpha=-0.5)
    einsum('dcab,bj->cdaj', I.vvvv, T1old, out=ITVvvOs, alpha=0.5)
    einsum('dkca,cbkj->bdaj', I.vovv - tr(I.vovv, (0, 1, 3, 2)), T2old, out=ITVvvOs, alpha=-1.0)
    einsum('dkac,bcjk->bdaj', I.vovv, T2anti, out=ITVvvOs)
    einsum('djak,bj->bdak', IvOvOs1, T1old, out=ITVvvOs, alpha=-1.0)
    einsum('kjal,cbkj->bcal', I.oovo, TTempab, out=ITVvvOs, alpha=0.5)
    einsum('jkal,cbjk->bcal', I.oovo, T2old, out=ITVvvOs, alpha=0.25)
    einsum('la,dclk->cdak', Iovs, T2old, out=ITVvvOs, alpha=-0.5)
    einsum('bkac,dckl->bdal', IvOVvs, T2old, out=ITVvvOs, alpha=-1.0)
    einsum('klja,dclk->cdaj', IoOoVs, TTempab, out=ITVvvOs, alpha=0.5)
    einsum('klja,dckl->cdaj', IoOOvs, T2old, out=ITVvvOs, alpha=-0.25)
    einsum('ikbc,cbak->ia', L2old, ITVvvOs, out=L1, alpha=fac)
    del ITVvvOs

    ITvVvOs = like(- 0.5*I.vvvo, T2old)
    einsum('cjak,bj->cbak', I.vovo, T1old, out=ITvVvOs)
    einsum('ka,bckj->bcaj', F.ov, T2old, out=ITvVvOs, alpha=0.5)
    einsum('cdab,bj->cdaj', I.vvvv, T1old, out=ITvVvOs, alpha=-0.5)
    einsum('kdac,bckj->bdaj', I.ovvv, T2old, out=ITvVvOs)
    einsum('djak,bj->bdak', IvOVos1, T1old, out=ITvVvOs, alpha=-1.0)
    einsum('jkal,bcjk->bcal', I.oovo, TTempab, out=ITvVvOs, alpha=-0.5)
    einsum('kjal,bckj->bcal', I.oovo, T2old, out=ITvVvOs, alpha=-0.25)
    einsum('la,cdlk->cdak', Iovs, T2old, out=ITvVvOs, alpha=0.5)
    einsum('bkac,cdkl->bdal', Ivovvs, T2old, out=ITvVvOs)
    einsum('bkac,cdkl->bdal', IvOvVs, T2anti, out=ITvVvOs)
    einsum('klja,cdkl->cdaj', IoOOvs, TTempab, out=ITvVvOs, alpha=0.5)
    einsum('klja,cdlk->cdaj', IoOoVs, T2old, out=ITvVvOs, alpha=-0.25)
    einsum('ikcb,cbak->ia', L2old, ITvVvOs, out=L1, alpha=-fac)
    del ITvVvOs

    # OV
    ITovs = Iovs + F.ov
    tempab = einsum('jb,ia->ijab', L1old, ITovs)
    tempab += tr(tempab, (1, 0, 3, 2))
    L2 += fac*tempab

    # VOVV
    ITvOvVs = IvOvVs - I.vovv
    tempab = einsum('ic,cjab->ijab', L1old, ITvOvVs)
    tempab += tr(tempab, (1, 0, 3, 2))
    L2 -= fac*tempab

    # OOOV
    IToOoVs = IoOoVs + I.ooov
    tempab = einsum('ka,ijkb->ijab', L1old, IToOoVs)
    tempab += tr(tempab, (1, 0, 3, 2))
    L2 -= fac*tempab

    # VOVO
    ITvovos = -Ivovos1 - Ivovos2 - I.vovo + tr(I.voov, (0, 1, 3, 2))
    einsum('jb,biaj->ia', L1old, ITvovos, out=L1, alpha=fac)
    einsum('djcb,ck->djbk', Ivovvs, T1old, out=ITvovos, alpha=-1.0)
    tempab = einsum('kjdb,diak->ijab', L2old, ITvovos)
    ITvOVos = -IvOVos1 - IvOVos2 + tr(I.voov, (0, 1, 3, 2))
    einsum('djcb,ck->djbk', IvOvVs, T1old, out=ITvOVos, alpha=-1.0)
    einsum('ikad,djbk->ijab', L2anti, ITvOVos, out=tempab)
    del ITvOVos
    ITVovOs = -IvOVos1 - IvOVos2 + tr(I.ovvo, (1, 0, 2, 3))
    einsum('jb,biaj->ia', L1old, ITVovOs, out=L1, alpha=fac)
    del ITVovOs
    ITvOvOs = -IvOvOs1 - IvOvOs2 - I.vovo
    einsum('djcb,ck->djbk', IvOVvs, T1old, out=ITvOvOs, alpha=-1.0)
    einsum('ikdb,djak->ijab', L2old, ITvOvOs, out=tempab)
    del ITvOvOs
    tempab += tr(tempab, (1, 0, 3, 2))
    L2 += fac*tempab

    # VVVV and OOOO: cqcpy's split intermediates (ITvVvVs/ITVvvVs, IToOoOs/IToOOos) combine into the
    # pair-symmetric dressed ladders
    #   Zv[cd,ab] = <cd|ab> + sum_kl tau[cd,kl] <kl|ab> - sum_k (<kd|ab> t_ck + <ck|ab> t_dk),
    #   Zo[ij,kl] = <ij|kl> + sum_cd <ij|cd> tau[cd,kl] + sum_c (<ij|cl> t_ck + <ij|kc> t_cl),   tau = T2 + t t,
    # with L2 += fac (L2 Zv + Zo L2), evaluated in the pair-packed basis.
    taup, oovvp, L2p = pack(TTempab + 0.5*T2old), pack(I.oovv), pack(L2old)
    Zv = like(I.vvvv, T2old)
    einsum('kdab,ck->cdab', I.ovvv, T1old, out=Zv, alpha=-1.0)
    einsum('ckab,dk->cdab', I.vovv, T1old, out=Zv, alpha=-1.0)
    Zvp = pack(Zv)
    del Zv
    pmm(taup, oovvp, out=Zvp)
    unpack(pmm(L2p, Zvp), out=L2, alpha=fac)
    del Zvp
    Zo = like(I.oooo, T2old)
    einsum('ijcl,ck->ijkl', I.oovo, T1old, out=Zo)
    einsum('ijkc,cl->ijkl', I.ooov, T1old, out=Zo)
    Zop = pack(Zo)
    del Zo
    pmm(oovvp, taup, out=Zop)
    unpack(pmm(Zop, L2p), out=L2, alpha=fac)
    del Zop, taup, L2p

    # OOVV
    IToovvs = einsum('ljdb,cdkl->kjcb', I.oovv - tr(I.oovv, (0, 1, 3, 2)), T2anti)
    einsum('jlbd,cdkl->kjcb', I.oovv, T2old, out=IToovvs)
    tempab = einsum('kjcb,kica->ijab', L2old, IToovvs)
    IToOvVs = einsum('ljdb,cdkl->kjcb', I.oovv, T2anti)
    einsum('ljdb,cdkl->kjcb', I.oovv - tr(I.oovv, (0, 1, 3, 2)), T2old, out=IToOvVs)
    einsum('ikac,kjcb->ijab', L2anti, IToOvVs, out=tempab)
    ITOOvvs = einsum('ljbd,cdlk->kjcb', I.oovv, T2old)
    einsum('ikcb,kjca->ijab', L2old, ITOOvvs, out=tempab)
    del ITOOvvs
    tempab += tr(tempab, (1, 0, 3, 2))
    L2 += fac*tempab

    # LT terms
    Lt1a = einsum('jkbd,bcjk->cd', L2anti, T2anti)
    einsum('kjdb,cbkj->cd', L2old, T2old, out=Lt1a, alpha=2.0)
    einsum('cd,dica->ia', Lt1a, I.vovv - tr(I.vovv, (0, 1, 3, 2)), out=L1, alpha=0.5*fac)
    einsum('db,bida->ia', Lt1a, Ivovvs, out=L1, alpha=-0.5*fac)

    einsum('cd,idac->ia', Lt1a, I.ovvv, out=L1, alpha=0.5*fac)
    einsum('db,bida->ia', Lt1a, IvOvVs, out=L1, alpha=-0.5*fac)

    Lt2a = einsum('jlbc,bcjk->lk', L2anti, T2anti)
    einsum('ljcb,cbkj->lk', L2old, T2old, out=Lt2a)
    einsum('ljbc,bckj->lk', L2old, T2old, out=Lt2a)
    einsum('lk,kila->ia', Lt2a, I.ooov - tr(I.oovo, (0, 1, 3, 2)), out=L1, alpha=-0.5*fac)
    einsum('jl,lija->ia', Lt2a, Iooovs, out=L1, alpha=-0.5*fac)

    einsum('lk,ikal->ia', Lt2a, I.oovo, out=L1, alpha=-0.5*fac)
    einsum('jl,lija->ia', Lt2a, IoOoVs, out=L1, alpha=-0.5*fac)

    tempab = 0.5*einsum('da,ijdb->ijab', Lt1a, I.oovv)
    einsum('jl,ilab->ijab', Lt2a, I.oovv, out=tempab, alpha=0.5)
    tempab += tr(tempab, (1, 0, 3, 2))
    L2 -= fac*tempab


def rccsd_1rdm_ba(T1, T2, L1, L2, tfac=1.0):
    pba = einsum('ia,bi->ba', L1, T1)
    einsum('kica,cbki->ba', L2 - tr(L2, (0, 1, 3, 2)), T2 - tr(T2, (0, 1, 3, 2)), out=pba, alpha=0.5)
    einsum('ikac,bcik->ba', L2, T2, out=pba)
    return pba


def rccsd_1rdm_ji(T1, T2, L1, L2, tfac=1.0):
    pji = -einsum('ja,ai->ji', L1, T1)
    einsum('kjca,caki->ji', L2 - tr(L2, (0, 1, 3, 2)), T2 - tr(T2, (0, 1, 3, 2)), out=pji, alpha=-0.5)
    einsum('jkac,acik->ji', L2, T2, out=pji, alpha=-1.0)
    return pji


def rccsd_1rdm_ai(T1, T2, L1, L2, tfac=1.0):
    T2tempaa = T2 - tr(T2, (0, 1, 3, 2)) - einsum('bi,aj->baji', T1, T1)
    T2tempab = T2

    pai = tfac*T1
    einsum('jb,baji->ai', L1, T2tempaa, out=pai)
    einsum('jb,abij->ai', L1, T2tempab, out=pai)

    Pac = 0.5*einsum('kjcb,abkj->ac', L2 - tr(L2, (0, 1, 3, 2)), T2 - tr(T2, (0, 1, 3, 2)))
    einsum('kjcb,abkj->ac', L2, T2, out=Pac)
    einsum('ac,ci->ai', Pac, T1, out=pai, alpha=-1.0)

    Pik = 0.5*einsum('kjcb,cbij->ik', L2 - tr(L2, (0, 1, 3, 2)), T2 - tr(T2, (0, 1, 3, 2)))
    einsum('kjcb,cbij->ik', L2, T2, out=Pik)
    einsum('ik,ak->ai', Pik, T1, out=pai, alpha=-1.0)

    return pai


def rccsd_2rdm_cdab(T1, T2, L1, L2):
    T2temp = T2 + einsum('ci,dj->cdij', T1, T1)
    Pcdab = einsum('ijab,cdij->cdab', L2, T2temp)
    return Pcdab


def rccsd_2rdm_ciab(T1, T2, L1, L2):
    Pciab = einsum('jiab,cj->ciab', L2, T1)

    return Pciab


def rccsd_2rdm_bcai(T1, T2, L1, L2):
    T2temp = T2 + einsum('ci,dj->cdij', T1, T1)
    Pbcai = einsum('ja,bcji->bcai', L1, T2temp)

    LT = einsum('jlad,bdjl->ba', L2 - tr(L2, (0, 1, 3, 2)), T2 - tr(T2, (0, 1, 3, 2)))
    einsum('jlad,bdjl->ba', L2, T2, out=LT, alpha=2.0)

    einsum('ba,ci->bcai', LT, T1, out=Pbcai, alpha=0.5)

    LTtempab1 = einsum('jkad,dcki->jcai', L2 - tr(L2, (0, 1, 3, 2)), T2)
    einsum('jkad,cdik->jcai', L2, T2 - tr(T2, (0, 1, 3, 2)), out=LTtempab1)
    LTtempab2 = einsum('kjad,cdki->jcai', L2, T2)

    einsum('jCaI,bj->bCaI', LTtempab1, T1, out=Pbcai)
    einsum('JbaI,CJ->bCaI', LTtempab2, T1, out=Pbcai, alpha=-1.0)

    einsum('jkad,bcjk,di->bcai', L2, T2temp, T1, out=Pbcai, alpha=-1.0)
    return Pbcai


def rccsd_2rdm_bjai(T1, T2, L1, L2):
    T2temp = T2 + einsum('bk,ci->bcki', T1, T1)

    Pbjai = -einsum('kJaC,bCkI->bJaI', L2, T2temp)
    return Pbjai


def rccsd_2rdm_bjia(T1, T2, L1, L2):
    Pbjia = einsum('bi,ja->bjia', T1, L1)
    T2temp = T2 - tr(T2, (0, 1, 3, 2)) + einsum('bk,ci->bcki', T1, T1)

    einsum('kjca,bcki->bjia', L2, T2temp, out=Pbjia, alpha=-1.0)
    einsum('kjac,bcik->bjia', L2 - tr(L2, (0, 1, 3, 2)), T2, out=Pbjia, alpha=-1.0)
    return Pbjia


def rccsd_2rdm_abij(T1, T2, L1, L2):
    T2a = T2 - tr(T2, (0, 1, 3, 2))
    L2a = L2 - tr(L2, (0, 1, 3, 2))
    Pabij = T2.copy()
    einsum('ai,bj->abij', T1, T1, out=Pabij)

    LTki = einsum('kc,ci->ki', L1, T1)
    tmp = -einsum('ki,abkj->abij', LTki, T2)
    einsum('kj,abik->abij', LTki, T2, out=tmp, alpha=-1.0)
    Pabij += tmp

    LTac = einsum('kc,ak->ac', L1, T1)
    tmp = -einsum('ac,cbij->abij', LTac, T2)
    einsum('bc,acij->abij', LTac, T2, out=tmp, alpha=-1.0)
    Pabij += tmp

    T2tempa = T2a - einsum('bk,cj->bcjk', T1, T1)
    LTbj = einsum('kc,bcjk->bj', L1, T2tempa)
    einsum('kc,bcjk->bj', L1, T2, out=LTbj)
    einsum('ai,bj->abij', LTbj, T1, out=Pabij)
    einsum('bj,ai->abij', LTbj, T1, out=Pabij)

    LToO = einsum('klcd,cdij->klij', L2, T2)
    einsum('klij,abkl->abij', LToO, T2, out=Pabij)

    LTlida = einsum('klcd,caki->lida', L2a, T2a)
    einsum('lkdc,acik->lida', L2, T2, out=LTlida)

    LTliDA = einsum('lkcd,caik->lida', L2, T2)
    LTlIdA = einsum('klcd,caki->lida', L2a, T2)
    einsum('lkdc,caki->lida', L2, T2a, out=LTlIdA)

    tmp = 0.5*einsum('lida,dblj->abij', LTlida, T2)
    einsum('lida,bdjl->abij', LTlIdA, T2a, out=tmp, alpha=0.5)
    einsum('ljda,dbil->abij', LTliDA, T2, out=tmp, alpha=0.5)
    einsum('lidb,adlj->abij', LTliDA, T2, out=tmp, alpha=0.5)
    einsum('ljdb,adil->abij', LTlIdA, T2a, out=tmp, alpha=0.5)
    einsum('ljdb,adil->abij', LTlida, T2, out=tmp, alpha=0.5)

    Pabij += tmp

    T2tempab = T2 + einsum('cj,ai->acij', T1, T1)
    Lcb = einsum('klcd,bdkl->cb', L2a, T2a)
    einsum('klcd,bdkl->cb', L2, T2, out=Lcb, alpha=2.0)
    tmp = -0.5*einsum('cb,acij->abij', Lcb, T2tempab)
    einsum('ca,cbij->abij', Lcb, T2tempab, out=tmp, alpha=-0.5)
    Pabij += tmp

    Lkj = einsum('klcd,cdjl->kj', L2a, T2a)
    einsum('klcd,cdjl->kj', L2, T2, out=Lkj, alpha=2.0)
    tmp = -0.5*einsum('kj,abik->abij', Lkj, T2tempab)
    einsum('ki,abkj->abij', Lkj, T2tempab, out=tmp, alpha=-0.5)
    Pabij += tmp

    T2tempab = T2 + einsum('ci,dj->cdij', T1, T1)
    LToO = einsum('klcd,cdij->klij', L2, T2tempab)
    einsum('kldc,dcij->klij', L2, T2, out=LToO)
    LTOo = -einsum('lkdc,dcij->klij', L2, T2)
    einsum('lkcd,cdij->klij', L2, T2tempab, out=LTOo, alpha=-1.0)
    tmp1 = einsum('klij,ak->alij', LToO, T1)
    tmp2 = einsum('klij,ak->alij', LTOo, T1)
    tmp = 0.25*einsum('alij,bl->abij', tmp1, T1)
    einsum('blij,al->abij', tmp2, T1, out=tmp, alpha=-0.25)
    Pabij += tmp

    LoOoV = einsum('klcd,ci->klid', L2, T1)
    LoOOv = -einsum('kldc,ci->klid', L2, T1)
    LoOoO = einsum('klid,dj->klij', LoOoV, T1)
    einsum('kljd,di->klij', LoOOv, T1, out=LoOoO, alpha=-1.0)
    einsum('klij,abkl->abij', LoOoO, T2tempab, out=Pabij, alpha=0.25)
    einsum('lkij,ablk->abij', LoOoO, T2, out=Pabij, alpha=0.25)

    Lalid = einsum('klcd,ak,ci->alid', L2a, T1, T1)
    LaLiD = einsum('klcd,ak,ci->alid', L2, T1, T1)
    LaLId = -einsum('kldc,ak,ci->alid', L2, T1, T1)

    tmp = einsum('alid,bdjl->abij', LaLiD, T2a)
    einsum('bljd,adil->abij', LaLiD, T2a, out=tmp)
    einsum('alid,dblj->abij', Lalid, T2, out=tmp)
    einsum('aljd,dbil->abij', LaLId, T2, out=tmp)
    einsum('blid,adlj->abij', LaLId, T2, out=tmp)
    einsum('bljd,adil->abij', Lalid, T2, out=tmp)

    Pabij -= tmp
    return Pabij


def rccsd_2rdm_jkai(T1, T2, L1, L2):
    Pjkai = -einsum('jkab,bi->jkai', L2, T1)
    return Pjkai


def rccsd_2rdm_kaij(T1, T2, L1, L2):
    T2temp = T2 + einsum('ci,dj->cdij', T1, T1)
    T2aa = T2 - tr(T2, (0, 1, 3, 2))
    Pkaij = -einsum('kb,baij->kaij', L1, T2temp)

    LTo = einsum('klcd,cdil->ki', L2 - tr(L2, (0, 1, 3, 2)), T2 - tr(T2, (0, 1, 3, 2)))
    einsum('klcd,cdil->ki', L2, T2, out=LTo, alpha=2.0)
    tmp = -0.5*einsum('ki,aj->kaij', LTo, T1)
    Pkaij += tmp

    Lklid = einsum('klcd,ci->klid', L2 - tr(L2, (0, 1, 3, 2)), T1)
    LkLiD = einsum('klcd,ci->klid', L2, T1)
    LkLId = -einsum('kldc,ci->klid', L2, T1)

    # (cqcpy evaluates a first `tmp` here that is overwritten unused; omitted)
    tmp = -einsum('klid,adjl->kaij', LkLiD, T2aa)
    einsum('klid,adjl->kaij', Lklid, T2, out=tmp, alpha=-1.0)
    einsum('kljd,adli->kaij', LkLId, T2, out=tmp, alpha=-1.0)

    Pkaij += tmp

    einsum('klbd,bdij,al->kaij', L2, T2temp, T1, out=Pkaij)

    return Pkaij


def rccsd_2rdm_klij(T1, T2, L1, L2):
    T2temp = T2 + einsum('ci,dj->cdij', T1, T1)
    Pklij = einsum('klab,abij->klij', L2, T2temp)
    return Pklij
