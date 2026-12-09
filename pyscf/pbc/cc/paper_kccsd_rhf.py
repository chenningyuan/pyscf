#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r'''Periodic restricted CCSD through the binary contractions of HPTB2004.

So Hirata, Rafal Podeszwa, Motoi Tobita, and Rodney J. Bartlett,
*Coupled-cluster singles and doubles for extended systems*, J. Chem. Phys. 120,
2581-2592 (2004), DOI 10.1063/1.1637577.

The route implements the direct-integral energy Eq. (32), T1/T2 Eqs. (35)-(36),
and intermediates Eqs. (37)-(45).  It follows native ``kccsd_rhf`` momentum
loops and denominator handling, but every tabled tensor product passes through
:func:`binary`.  Full non-RI MO integrals are required; no density-fitting
tensors enter this route.

Enable with ``cc.ccsd_route = 'paper'``.  ``cc.binary_backend`` replaces
``numpy.einsum`` and ``cc.record_binary(outdir)`` records operands.  Under
Rule 2A, contracted or operand-reusing momentum axes enter the binary
contractions with labels ``r, s, t`` (extent ``nk``), while conserved channel
momenta and pure-batch momentum indices remain call metadata.  The default
recorder selection saves the first call of each of the 40 cases; ``kptij='all'``
saves every call and an explicit tuple selects that exact momentum tuple.

The route holds W_oooo, W_vvvv, W_voov, and W_vovo as whole native k-point
arrays and raises ``MemoryError`` instead of activating native disk blocking.
It is a ground-state CCSD residual/energy route, not an IP/EA/EOM/Lambda route.
'''

import json
import os
import time
from collections import namedtuple

import numpy

from pyscf import __version__, lib
from pyscf.lib import logger
from pyscf.pbc.cc.kccsd_rhf import _get_epq
from pyscf.pbc.lib import kpts_helper
from pyscf.pbc.mp.kmp2 import padding_k_idx

ROUTE = 'Periodic restricted non-RI CCSD paper route (HPTB2004, Eqs. 32, 35-45)'
CORPUS = 'pbc_rccsd_corpus'
Case = namedtuple('Case', ['equation', 'a', 'b', 'c', 'coefficient', 'aliases'],
                  defaults=[()])
CASES = {
    'tau.t1_outer': Case('ria,sjb->rsijab', 'ria', 'sjb', 'rsijab', '+1',
                         ('ria,sjb->rsijab',) * 4),
    'fki.tau': Case('rsklcd,rsilcd->ki', 'rsklcd', 'rsilcd', 'ki', '+1',
                    ('rsklcd,rsilcd->ki',)),
    'fac.tau': Case('rsklcd,rsklad->ac', 'rsklcd', 'rsklad', 'ac', '-1',
                    ('rsklcd,rsklad->ac',)),
    'fkc.t1': Case('rsklcd,sld->rkc', 'rsklcd', 'sld', 'rkc', '+1'),
    'lki.fock_t1': Case('kc,ic->ki', 'kc', 'ic', 'ki', '+1'),
    'lki.w': Case('rsklic,slc->rki', 'rsklic', 'slc', 'rki', '+1',
                  ('rslkic,slc->rki',)),
    'lac.fock_t1': Case('kc,ka->ac', 'kc', 'ka', 'ac', '-1'),
    'lac.vovv': Case('rsakcd,skd->rac', 'rsakcd', 'skd', 'rac', '+1'),
    'woooo.t1': Case('rsklic,jc->rsklij', 'rsklic', 'jc', 'rsklij', '+1',
                     ('rslkjc,ic->rsklij',)),
    'woooo.tau': Case('rtklcd,stijcd->rsklij', 'rtklcd', 'stijcd', 'rsklij', '+1',
                      ('rtklcd,stijcd->rsklij',)),
    'wvvvv.t1': Case('rsakcd,kb->rsabcd', 'rsakcd', 'kb', 'rsabcd', '-1',
                     ('rsbkdc,ka->rsabcd',)),
    'wvoov.t1_virtual': Case('rsakdc,id->rsakic', 'rsakdc', 'id', 'rsakic', '+1'),
    'wvoov.t1_occupied': Case('rslkic,la->rsakic', 'rslkic', 'la', 'rsakic', '-1'),
    'wvoov.tau': Case('rsklcd,stliad->trakic', 'rsklcd', 'stliad', 'trakic', '-1/2'),
    'wvoov.exchange': Case('rsklcd,stilad->trakic', 'rsklcd', 'stilad', 'trakic', '+1/2'),
    'wvovo.t1_virtual': Case('rsakcd,id->rsakci', 'rsakcd', 'id', 'rsakci', '+1'),
    'wvovo.t1_occupied': Case('rsklic,la->rsakci', 'rsklic', 'la', 'rsakci', '-1'),
    'wvovo.tau': Case('rslkcd,stliad->trakci', 'rslkcd', 'stliad', 'trakci', '-1/2'),
    't2.vvvv': Case('rsabcd,tsijcd->trijab', 'rsabcd', 'tsijcd', 'trijab', '+1'),
    't2.virtual_dress': Case('rskbic,ka->rsabic', 'rskbic', 'ka', 'rsabic', '-1'),
    't2.occupied_dress': Case('rsakic,jc->rsakij', 'rsakic', 'jc', 'rsakij', '+1'),
    't2.lvv': Case('ac,rsijcb->rsijab', 'ac', 'rsijcb', 'rsijab', '+1'),
    't2.loo': Case('ki,rskjab->rsijab', 'ki', 'rskjab', 'rsijab', '-1'),
    't2.virtual': Case('rsabic,jc->rsijab', 'rsabic', 'jc', 'rsijab', '+1'),
    't2.occupied': Case('rsakij,kb->rsijab', 'rsakij', 'kb', 'rsijab', '-1'),
    't2.wvoov_exchange': Case('rsakic,stkjbc->rtijab', 'rsakic', 'stkjbc', 'rtijab', '-1'),
    't2.wvovo_exchange': Case('rsbkci,stkjac->rtijab', 'rsbkci', 'stkjac', 'rtijab', '-1'),
    't2.oooo': Case('rsklij,rtklab->stijab', 'rsklij', 'rtklab', 'stijab', '+1/2'),
    't2.wvoov_wvovo': Case('rsakic,stkjcb->rtijab', 'rsakic', 'stkjcb', 'rtijab', '+1',
                           ('rsakci,stkjcb->rtijab',)),
    'energy.w': Case('rstijab,rstijab->', 'rstijab', 'rstijab', '', '+1/Nk',
                     ('rstijab,rstijba->',)),
    'energy.t1_fov': Case('ria,ria->', 'ria', 'ria', '', '+2/Nk'),
    't1.outer_sv': Case('ric,skd->rsikcd', 'ric', 'skd', 'rsikcd', '+1'),
    't1.outer_so': Case('rka,slc->rsklac', 'rka', 'slc', 'rsklac', '+1'),
    't1.fock_t1t1': Case('kc,ikac->ia', 'kc', 'ikac', 'ia', '-2'),
    't1.fvv': Case('ac,ic->ia', 'ac', 'ic', 'ia', '+1'),
    't1.foo': Case('ki,ka->ia', 'ki', 'ka', 'ia', '-1'),
    't1.fov_theta': Case('rkc,srkica->sia', 'rkc', 'srkica', 'sia', '+1'),
    't1.w': Case('rsakic,skc->ria', 'rsakic', 'skc', 'ria', '+1',
                 ('rskaic,skc->ria',)),
    't1.svovv': Case('rsakcd,rsikcd->ia', 'rsakcd', 'rsikcd', 'ia', '+1'),
    't1.sooov': Case('rsklic,rsklac->ia', 'rsklic', 'rsklac', 'ia', '-1'),
}


def binary(cc, case_id, A, B, kptij, equation=None):
    '''Evaluate one corpus binary and pass its whole operands to the recorder.'''
    case = CASES[case_id]
    equation = case.equation if equation is None else equation
    if equation != case.equation and equation not in case.aliases:
        raise ValueError('Equation %s is not declared for %s.' % (equation, case_id))
    backend = getattr(cc, 'binary_backend', None)
    recorder = getattr(cc, '_binary_recorder', None)
    if recorder is not None:
        t0 = time.perf_counter()
    if backend is None:
        C = numpy.einsum(equation, A, B)
    else:
        C = backend(equation, A, B)
    C = numpy.asarray(C)
    if recorder is not None:
        recorder.record(case_id, equation, A, B, C, kptij, time.perf_counter() - t0)
    return C


def _outer(cc, A, B, kptij):
    return binary(cc, 'tau.t1_outer', A, B, kptij)


def _check_memory(cc, t1):
    nkpts, nocc, nvir = t1.shape
    need = (nocc**4 + nvir**4 + 2 * nocc**2 * nvir**2) * nkpts**3 * 16 / 1e6
    avail = cc.max_memory - lib.current_memory()[0]
    if need > avail:
        raise MemoryError(
            'The RCCSD paper route holds four whole W intermediate arrays: %.0f MB '
            'are needed but only %.0f MB are left of max_memory = %d MB.'
            % (need, avail, cc.max_memory))


def _pp_partner(kconserv, Q):
    '''Partner k2 such that k1 + k2 == k0 + kQ (mod G).'''
    return kconserv[0, :, Q]


def _ph_minus(kconserv, q):
    '''Partner k2 such that k1 - k2 == kq - k0 (mod G).'''
    return kconserv[:, q, 0]


def _ph_plus(kconserv, q):
    '''Partner k2 such that k2 - k1 == kq - k0 (mod G).'''
    return kconserv[:, 0, q]


def intermediates(cc, t1, t2, eris):
    '''Build native F/L/W arrays via Rule 2A conserved-sector contractions.'''
    nkpts, nocc, nvir = t1.shape
    kconserv = cc.khelper.kconserv
    k_all = numpy.arange(nkpts)
    r_col = k_all[:, None]
    s_row = k_all[None, :]
    fock = eris.fock
    fov = fock[:, :nocc, nocc:]

    t1_outer = _outer(cc, t1, t1, ())
    tau = t2.copy()
    tau[r_col, s_row, r_col] += t1_outer

    Foo = fock[:, :nocc, :nocc].copy()
    for ki in range(nkpts):
        kd_idx = kconserv[ki, s_row, r_col]
        vertex = (2 * eris.oovv[ki]
                  - eris.oovv[ki, r_col, kd_idx].transpose(0, 1, 2, 3, 5, 4))
        Foo[ki] += binary(cc, 'fki.tau', vertex, tau[ki], (ki,))

    Fvv = fock[:, nocc:, nocc:].copy()
    for ka in range(nkpts):
        kd_idx = kconserv[r_col, ka, s_row]
        vertex = (2 * eris.oovv[:, :, ka]
                  - eris.oovv[r_col, s_row, kd_idx].transpose(0, 1, 2, 3, 5, 4))
        Fvv[ka] -= binary(cc, 'fac.tau', vertex, tau[:, :, ka], (ka,))

    vertex = (2 * eris.oovv[r_col, s_row, r_col]
              - eris.oovv[r_col, s_row, s_row].transpose(0, 1, 2, 3, 5, 4))
    Fov = fov + binary(cc, 'fkc.t1', vertex, t1, ())

    Loo = Foo.copy()
    for ki in range(nkpts):
        Loo[ki] += binary(cc, 'lki.fock_t1', fov[ki], t1[ki], (ki,))
    vertex = (2 * eris.ooov[r_col, s_row, r_col]
              - eris.ooov[s_row, r_col, r_col].transpose(0, 1, 3, 2, 4, 5))
    Loo += binary(cc, 'lki.w', vertex, t1, ())

    Lvv = Fvv.copy()
    for ka in range(nkpts):
        Lvv[ka] -= binary(cc, 'lac.fock_t1', fov[ka], t1[ka], (ka,))
    vertex = (2 * eris.vovv[r_col, s_row, r_col]
              - eris.vovv[r_col, s_row, s_row].transpose(0, 1, 2, 3, 5, 4))
    Lvv += binary(cc, 'lac.vovv', vertex, t1, ())

    Woooo = eris.oooo.copy()
    for kj in range(nkpts):
        ki_idx = kconserv[r_col, kj, s_row]
        Woooo[r_col, s_row, ki_idx] += binary(
            cc, 'woooo.t1', eris.ooov[r_col, s_row, ki_idx], t1[kj], (kj,))
    for ki in range(nkpts):
        kj_idx = kconserv[r_col, ki, s_row]
        Woooo[:, :, ki] += binary(
            cc, 'woooo.t1', eris.ooov[s_row, r_col, kj_idx], t1[ki], (ki,),
            equation='rslkjc,ic->rsklij')
    for Q in range(nkpts):
        pp_Q = _pp_partner(kconserv, Q)
        A = eris.oovv[r_col, pp_Q[r_col], s_row]
        B = tau[r_col, pp_Q[r_col], s_row]
        Woooo[r_col, pp_Q[r_col], s_row] += binary(cc, 'woooo.tau', A, B, (Q,))
    for kk in range(nkpts):
        for kl in range(kk + 1):
            for ki in range(nkpts):
                kj = kconserv[kk, ki, kl]
                Woooo[kl, kk, kj] = Woooo[kk, kl, ki].transpose(1, 0, 3, 2)

    Wvvvv = eris.vvvv.copy()
    for kb in range(nkpts):
        Wvvvv[:, kb, :] -= binary(cc, 'wvvvv.t1', eris.vovv[:, kb, :], t1[kb], (kb,))
    for ka in range(nkpts):
        kd_idx = kconserv[ka, s_row, r_col]
        Wvvvv[ka] -= binary(
            cc, 'wvvvv.t1', eris.vovv[r_col, ka, kd_idx], t1[ka], (ka,),
            equation='rsbkdc,ka->rsabcd')
    for ka in range(nkpts):
        for kb in range(ka + 1):
            for kc in range(nkpts):
                kd = kconserv[ka, kc, kb]
                Wvvvv[kb, ka, kd] = Wvvvv[ka, kb, kc].transpose(1, 0, 3, 2)

    # Wvoov and Wvovo use tau2 = t2 + 2 * t1_outer on the diagonal block.
    tau[r_col, s_row, r_col] += t1_outer

    Wvoov = eris.voov.copy()
    for ki in range(nkpts):
        Wvoov[:, :, ki] += binary(cc, 'wvoov.t1_virtual', eris.vovv[:, :, ki], t1[ki], (ki,))
    for ka in range(nkpts):
        Wvoov[ka] -= binary(cc, 'wvoov.t1_occupied', eris.ooov[ka], t1[ka], (ka,))
    for q in range(nkpts):
        kc_r = _ph_plus(kconserv, q)[:, None]
        ki_t = _ph_minus(kconserv, q)[None, :]
        ki_col = _ph_minus(kconserv, q)[:, None]
        A_tau = eris.oovv[r_col, s_row, kc_r]
        B_tau = tau[r_col, ki_t, s_row]
        Wvoov[r_col, s_row, ki_col] -= .5 * binary(cc, 'wvoov.tau', A_tau, B_tau, (q,))
        A_ex = (2 * A_tau
                - eris.oovv[s_row, r_col, kc_r].transpose(0, 1, 3, 2, 4, 5))
        B_ex = t2[ki_t, r_col, s_row]
        Wvoov[r_col, s_row, ki_col] += .5 * binary(cc, 'wvoov.exchange', A_ex, B_ex, (q,))

    ka_3 = k_all[:, None, None]
    kk_3 = k_all[None, :, None]
    kc_3 = k_all[None, None, :]
    ki_3 = kconserv[ka_3, kc_3, kk_3]
    Wvovo = eris.ovov[kk_3, ka_3, ki_3].transpose(0, 1, 2, 4, 3, 6, 5).copy()
    for ki in range(nkpts):
        kc_idx = kconserv[r_col, ki, s_row]
        Wvovo[r_col, s_row, kc_idx] += binary(
            cc, 'wvovo.t1_virtual', eris.vovv[r_col, s_row, kc_idx], t1[ki], (ki,))
    for ka in range(nkpts):
        ki_idx = kconserv[ka, s_row, r_col]
        Wvovo[ka] -= binary(
            cc, 'wvovo.t1_occupied', eris.ooov[r_col, ka, ki_idx], t1[ka], (ka,))
    for q in range(nkpts):
        kc_r = _ph_plus(kconserv, q)[:, None]
        kc_row = _ph_plus(kconserv, q)[None, :]
        ki_t = _ph_minus(kconserv, q)[None, :]
        A = eris.oovv[s_row, r_col, kc_r]
        B = tau[r_col, ki_t, s_row]
        Wvovo[r_col, s_row, kc_row] -= .5 * binary(cc, 'wvovo.tau', A, B, (q,))

    return dict(Foo=Foo, Fvv=Fvv, Fov=Fov, Loo=Loo, Lvv=Lvv, Woooo=Woooo,
                Wvvvv=Wvvvv, Wvoov=Wvoov, Wvovo=Wvovo)


def _t1_residual(cc, t1, t2, eris, imd):
    nkpts, nocc, nvir = t1.shape
    kconserv = cc.khelper.kconserv
    k_all = numpy.arange(nkpts)
    r_col = k_all[:, None]
    s_row = k_all[None, :]
    fov = eris.fock[:, :nocc, nocc:]
    r1 = numpy.array(fov, dtype=t1.dtype).conj()
    Foo, Fvv, Fov = imd['Foo'], imd['Fvv'], imd['Fov']

    t1_outer = _outer(cc, t1, t1, ())
    for ka in range(nkpts):
        outer = t1_outer[ka, ka].transpose(1, 0, 2, 3)
        r1[ka] -= 2 * binary(cc, 't1.fock_t1t1', fov[ka], outer, (ka,))
        r1[ka] += binary(cc, 't1.fvv', Fvv[ka], t1[ka], (ka,))
        r1[ka] -= binary(cc, 't1.foo', Foo[ka], t1[ka], (ka,))

    tau_term = (2 * t2[s_row, r_col, s_row]
                - t2[r_col, s_row, s_row].transpose(0, 1, 3, 2, 4, 5))
    tau_term[k_all, k_all] += t1_outer[k_all, k_all].transpose(0, 1, 2, 4, 3)
    r1 += binary(cc, 't1.fov_theta', Fov, tau_term, ())

    vertex = (2 * eris.voov[r_col, s_row, r_col]
              - eris.ovov[s_row, r_col, r_col].transpose(0, 1, 3, 2, 4, 5))
    r1 += binary(cc, 't1.w', vertex, t1, ())

    outer_sv = binary(cc, 't1.outer_sv', t1, t1, ())
    tau1 = t2.copy()
    tau1[r_col, s_row, r_col] += outer_sv
    for ka in range(nkpts):
        kd_idx = kconserv[ka, s_row, r_col]
        svovv = (2 * eris.vovv[ka]
                 - eris.vovv[ka, r_col, kd_idx].transpose(0, 1, 2, 3, 5, 4))
        r1[ka] += binary(cc, 't1.svovv', svovv, tau1[ka], (ka,))

    outer_so = binary(cc, 't1.outer_so', t1, t1, ())
    tau2 = t2.copy()
    tau2[r_col, s_row, r_col] += outer_so
    for ka in range(nkpts):
        sooov = (2 * eris.ooov[:, :, ka]
                 - eris.ooov[s_row, r_col, ka].transpose(0, 1, 3, 2, 4, 5))
        r1[ka] -= binary(cc, 't1.sooov', sooov, tau2[:, :, ka], (ka,))
    return r1


def _add_permuted_all(target, value, kconserv):
    nkpts = target.shape[0]
    k_all = numpy.arange(nkpts)
    ki = k_all[:, None, None]
    kj = k_all[None, :, None]
    ka = k_all[None, None, :]
    kb = kconserv[ki, ka, kj]
    target += value
    target[kj, ki, kb] += value.transpose(0, 1, 2, 4, 3, 6, 5)


def _t2_residual(cc, t1, t2, eris, imd):
    nkpts, nocc, nvir = t1.shape
    kconserv = cc.khelper.kconserv
    k_all = numpy.arange(nkpts)
    r_col = k_all[:, None]
    s_row = k_all[None, :]
    r2 = numpy.asarray(eris.oovv).conj().copy()
    r2_perm = numpy.zeros_like(r2)
    Woooo, Wvvvv = imd['Woooo'], imd['Wvvvv']
    Loo, Lvv = imd['Loo'], imd['Lvv']

    t1_outer = _outer(cc, t1, t1, ())
    tau = t2.copy()
    tau[r_col, s_row, r_col] += t1_outer

    for Q in range(nkpts):
        pp_Q = _pp_partner(kconserv, Q)
        A = Woooo[r_col, pp_Q[r_col], s_row]
        B = tau[r_col, pp_Q[r_col], s_row]
        r2_perm[r_col, pp_Q[r_col], s_row] += .5 * binary(cc, 't2.oooo', A, B, (Q,))

    for Q in range(nkpts):
        pp_Q = _pp_partner(kconserv, Q)
        A = Wvvvv[r_col, pp_Q[r_col], s_row]
        B = tau[r_col, pp_Q[r_col], s_row]
        r2[r_col, pp_Q[r_col], s_row] += binary(cc, 't2.vvvv', A, B, (Q,))

    for ka in range(nkpts):
        r2_perm[:, :, ka] += binary(cc, 't2.lvv', Lvv[ka], t2[:, :, ka], (ka,))
    for ki in range(nkpts):
        r2_perm[ki] -= binary(cc, 't2.loo', Loo[ki], t2[ki], (ki,))

    ka_3 = k_all[:, None, None]
    kb_3 = k_all[None, :, None]
    ki_3 = k_all[None, None, :]
    kc_3 = kconserv[ka_3, ki_3, kb_3]
    virtual = eris.vovv[kc_3, ki_3, kb_3].transpose(0, 1, 2, 6, 5, 4, 3).conj().copy()
    for ka in range(nkpts):
        virtual[ka] -= binary(cc, 't2.virtual_dress', eris.ovov[ka], t1[ka], (ka,))
    for kj in range(nkpts):
        kb_idx = kconserv[r_col, s_row, kj]
        r2_perm[:, kj, :] += binary(
            cc, 't2.virtual', virtual[s_row, kb_idx, r_col], t1[kj], (kj,))

    ki_3 = k_all[:, None, None]
    kj_3 = k_all[None, :, None]
    ka_3 = k_all[None, None, :]
    kk_3 = kconserv[ki_3, ka_3, kj_3]
    occupied = eris.ooov[kj_3, ki_3, kk_3].transpose(0, 1, 2, 6, 5, 4, 3).conj().copy()
    for kj in range(nkpts):
        kk_idx = kconserv[r_col, s_row, kj]
        occupied[:, kj, :] += binary(
            cc, 't2.occupied_dress', eris.voov[s_row, kk_idx, r_col], t1[kj], (kj,))
    for kb in range(nkpts):
        kj_idx = kconserv[s_row, r_col, kb]
        r2_perm[r_col, kj_idx, s_row] -= binary(
            cc, 't2.occupied', occupied[r_col, kj_idx, s_row], t1[kb], (kb,))

    Wvoov, Wvovo = imd['Wvoov'], imd['Wvovo']
    for q in range(nkpts):
        ki_r = _ph_minus(kconserv, q)[:, None]
        kc_s = _ph_plus(kconserv, q)[None, :]
        kc_col = _ph_plus(kconserv, q)[:, None]
        kb_t = _ph_minus(kconserv, q)[None, :]
        Wvoov_q = Wvoov[r_col, s_row, ki_r]
        vertex = (2 * Wvoov_q
                  - Wvovo[r_col, s_row, kc_s].transpose(0, 1, 2, 3, 5, 4))
        r2_perm[ki_r, s_row, r_col] += binary(
            cc, 't2.wvoov_wvovo', vertex, t2[r_col, s_row, kc_col], (q,))
        r2_perm[ki_r, s_row, r_col] -= binary(
            cc, 't2.wvoov_exchange', Wvoov_q, t2[r_col, s_row, kb_t], (q,))
        Wvovo_q = Wvovo[r_col, s_row, kc_s]
        ka_t = _ph_minus(kconserv, q)[None, :]
        r2_perm[ki_r, s_row, ka_t] -= binary(
            cc, 't2.wvovo_exchange', Wvovo_q, t2[r_col, s_row, ka_t], (q,))

    _add_permuted_all(r2, r2_perm, kconserv)
    return r2


def update_amps(cc, t1, t2, eris):
    '''Return one native-normalized CCSD amplitude update through paper binaries.'''
    _check_memory(cc, t1)
    nkpts, nocc, nvir = t1.shape
    imd = intermediates(cc, t1, t2, eris)
    mo_e_o = [e[:nocc] for e in eris.mo_energy]
    mo_e_v = [e[nocc:] + cc.level_shift for e in eris.mo_energy]
    for k in range(nkpts):
        for key, energies, size in (('Foo', mo_e_o, nocc), ('Loo', mo_e_o, nocc),
                                    ('Fvv', mo_e_v, nvir), ('Lvv', mo_e_v, nvir)):
            imd[key][k][numpy.diag_indices(size)] -= energies[k]
    r1 = _t1_residual(cc, t1, t2, eris, imd)
    r2 = _t2_residual(cc, t1, t2, eris, imd)

    nonzero_opadding, nonzero_vpadding = padding_k_idx(cc, kind='split')
    for ki in range(nkpts):
        eia = _get_epq([0, nocc, ki, mo_e_o, nonzero_opadding],
                       [0, nvir, ki, mo_e_v, nonzero_vpadding], fac=[1.0, -1.0])
        r1[ki] /= eia
    for ki, kj, ka in kpts_helper.loop_kkk(nkpts):
        kb = cc.khelper.kconserv[ki, ka, kj]
        eia = _get_epq([0, nocc, ki, mo_e_o, nonzero_opadding],
                       [0, nvir, ka, mo_e_v, nonzero_vpadding], fac=[1.0, -1.0])
        ejb = _get_epq([0, nocc, kj, mo_e_o, nonzero_opadding],
                       [0, nvir, kb, mo_e_v, nonzero_vpadding], fac=[1.0, -1.0])
        r2[ki, kj, ka] /= eia[:, None, :, None] + ejb[:, None, :]
    return r1, r2


def energy_complex(cc, t1, t2, eris):
    '''Evaluate the complex Eq. (32) sum before the native real-part convention.'''
    nkpts, nocc, nvir = t1.shape
    kconserv = cc.khelper.kconserv
    k_all = numpy.arange(nkpts)
    r_col = k_all[:, None]
    s_row = k_all[None, :]
    value = 2 * binary(cc, 'energy.t1_fov', eris.fock[:, :nocc, nocc:], t1, ())
    t1_outer = _outer(cc, t1, t1, ())
    tau = t2.copy()
    tau[r_col, s_row, r_col] += t1_outer
    ki_3 = k_all[:, None, None]
    kj_3 = k_all[None, :, None]
    ka_3 = k_all[None, None, :]
    kb_3 = kconserv[ki_3, ka_3, kj_3]
    vertex = (2 * eris.oovv
              - eris.oovv[ki_3, kj_3, kb_3].transpose(0, 1, 2, 3, 4, 6, 5))
    value += binary(cc, 'energy.w', tau, vertex, ())
    return value / nkpts


def energy(cc, t1, t2, eris):
    '''Return the real correlation energy, matching native ``kccsd_rhf.energy``.'''
    return float(numpy.asarray(energy_complex(cc, t1, t2, eris)).real)


def _macs(case, A, B):
    size = {}
    for labels, arr in ((case.a, A), (case.b, B)):
        size.update(zip(labels, numpy.shape(arr)))
    return int(numpy.prod(list(size.values()))) if size else 1


class BinaryRecorder(lib.StreamObject):
    '''Print and save operands of the periodic RCCSD paper route.'''

    _keys = {'verbose', 'outdir', 'cases', 'kptij', 'max_bytes', 'print_calls',
             'print_arrays', 'print_threshold', 'system'}

    def __init__(self, cc, outdir, cases=None, kptij=None, max_bytes=32 * 1024**3,
                 print_calls=True, print_arrays=False, print_threshold=100000,
                 system=None, verbose=None):
        self.cc = cc
        self.stdout = cc.stdout
        self.verbose = max(cc.verbose, logger.INFO) if verbose is None else verbose
        self.outdir = outdir
        self.cases = set(CASES) if cases is None else set(cases)
        unknown = self.cases.difference(CASES)
        if unknown:
            raise ValueError('Unknown case ids %s; known: %s' % (sorted(unknown), sorted(CASES)))
        if kptij is not None and kptij != 'all':
            self.kptij = tuple(int(k) for k in kptij)
        else:
            self.kptij = kptij
        self.max_bytes = max_bytes
        self.print_calls = print_calls
        self.print_arrays = print_arrays
        self.print_threshold = print_threshold
        self.system = system
        self.calls = []
        self.n_calls = 0
        self.n_calls_per_case = {}
        self.saved_bytes = 0
        self.truncated = False

    def __enter__(self):
        os.makedirs(self.outdir, exist_ok=True)
        self._previous = getattr(self.cc, '_binary_recorder', None)
        self.cc._binary_recorder = self
        self._log = logger.Logger(self.stdout, self.verbose)
        self._write_manifest()
        return self

    def __exit__(self, type_, value, traceback):
        self.cc._binary_recorder = self._previous
        self._write_manifest()
        return False

    def record(self, case_id, equation, A, B, C, kptij, seconds):
        case = CASES[case_id]
        kptij = tuple(int(k) for k in kptij)
        self.n_calls += 1
        self.n_calls_per_case[case_id] = self.n_calls_per_case.get(case_id, 0) + 1
        if case_id not in self.cases:
            return
        if self.kptij is None:
            selected = all(call['case'] != case_id for call in self.calls)
        elif self.kptij == 'all':
            selected = True
        else:
            selected = kptij == self.kptij
        saved = ''
        if selected:
            A, B, C = numpy.asarray(A), numpy.asarray(B), numpy.asarray(C)
            nbytes = A.nbytes + B.nbytes + C.nbytes
            if self.saved_bytes + nbytes > self.max_bytes:
                if not self.truncated:
                    self._log.warn('Binary recorder: max_bytes = %d reached; further '
                                   'contractions are not saved.', self.max_bytes)
                self.truncated = True
            else:
                entry = dict(case=case_id, equation=equation, corpus=CORPUS,
                             corpus_case=case_id, kptij=list(kptij),
                             coefficient=case.coefficient, dtype=str(C.dtype),
                             macs=_macs(case, A, B), seconds=seconds, n_call=self.n_calls)
                for role, labels, arr in (('A', case.a, A), ('B', case.b, B), ('C', case.c, C)):
                    fname = '%s__%06d__%s.npy' % (case_id, self.n_calls, role)
                    numpy.save(os.path.join(self.outdir, fname), arr)
                    entry[role] = dict(indices=labels, shape=list(arr.shape), file=fname,
                                       dtype=str(arr.dtype),
                                       norm=float(numpy.vdot(arr, arr).real)**.5)
                    self.saved_bytes += arr.nbytes
                self.calls.append(entry)
                self._write_manifest()
                saved = '  saved'
        if self.print_calls:
            self._log.info('paper route  %-24s %-18s k=%-20s A%-18s B%-18s C%-16s '
                           '%-10s %9.3f ms%s', case_id, equation,
                           '-'.join(str(k) for k in kptij), list(numpy.shape(A)),
                           list(numpy.shape(B)), list(numpy.shape(C)), C.dtype,
                           seconds * 1e3, saved)
        if self.print_arrays:
            with numpy.printoptions(threshold=self.print_threshold, linewidth=120):
                print('--- %s  %s  k=%s' % (case_id, equation, kptij), file=self.stdout)
                for role, arr in (('A', A), ('B', B), ('C', C)):
                    print('%s =\n%s' % (role, arr), file=self.stdout)

    def _write_manifest(self):
        manifest = dict(pyscf=__version__, route=ROUTE, system=self._system(),
                        n_contractions=self.n_calls,
                        n_calls_per_case=self.n_calls_per_case,
                        saved_bytes=self.saved_bytes, truncated=self.truncated,
                        calls=self.calls)
        fname = os.path.join(self.outdir, 'manifest.json')
        with open(fname + '.tmp', 'w') as fh:
            json.dump(manifest, fh, indent=1)
        os.replace(fname + '.tmp', fname)

    def _system(self):
        cc = self.cc
        info = dict(nkpts=int(cc.nkpts), nmo=int(cc.nmo), nocc=int(cc.nocc), o=int(cc.nocc),
                    v=int(cc.nmo - cc.nocc), naux=0, integral_route='direct non-RI')
        mf = getattr(cc, '_scf', None)
        cell = getattr(mf, 'mol', None)
        if cell is not None:
            info.update(atom=getattr(cell, '_atom', None),
                        lattice=numpy.asarray(cell.a).tolist(),
                        kpts=numpy.asarray(mf.kpts).tolist(), nao=cell.nao_nr(),
                        nelectron=cell.nelectron, dimension=cell.dimension)
        if self.system is not None:
            info.update(self.system)
        info.update(getattr(cc, '_paper_route_info', {}))
        return info
