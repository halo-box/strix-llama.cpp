import os
import sys

KDT = os.environ.get('GDN_KDT', '1') == '1'
GATE = os.environ.get('GDN_GATE', '0') == '1'
ABL = set(a for a in os.environ.get('GDN_SPLIT_ABL', '').split(',') if a)

CN = 32
NT = CN // 16
DK = DV = 128
HV = 32
HK = 16
VSPLIT = int(os.environ.get("GDN_VSPLIT", "2"))
VCOLS = DV // VSPLIT
SLOT_H = 2176
SLOT_F = 1088
KHS = DK + 8
TS = CN + 8
VS = VCOLS + 4
V8 = "vector<8xf32>"
FH = "vector<16xf16>"
SH = "shape [%k16, %k16]"


class Emit:
    def __init__(self):
        self.out = []
        self.consts = set()

    def __call__(self, s):
        self.out.append(s)

    def ci(self, n):
        self.consts.add(n)
        return f"%k{n}"

    def bar(self, ind="    "):
        self(f"{ind}kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")

    def to_rhs(self, n, src, ind="    "):
        P = self
        P(f"{ind}%{n}_h = vector.fptrunc {src} : {V8} to vector<8xf16>")
        P(f"{ind}%{n}_w = vector.bitcast %{n}_h : vector<8xf16> to vector<4xi32>")
        for j in range(4):
            P(f"{ind}%{n}_e{j} = vector.extract %{n}_w[{j}] : vector<4xi32> -> i32")
            P(f"{ind}%{n}_o{j}, %{n}_u{j} = kernel.subgroup.shuffle<xor> %{n}_e{j}, %exchange, %width : i32, i32, i32")
        P(f"{ind}%{n}_pw = vector.from_elements {', '.join(f'%{n}_o{j}' for j in range(4))} : vector<4xi32>")
        P(f"{ind}%{n}_ph = vector.bitcast %{n}_pw : vector<4xi32> to vector<8xf16>")
        P(f"{ind}%{n}_ev = scf.select %hi_half, %{n}_ph, %{n}_h : vector<8xf16>")
        P(f"{ind}%{n}_od = scf.select %hi_half, %{n}_h, %{n}_ph : vector<8xf16>")
        P(f"{ind}%{n}_f = vector.interleave<0> %{n}_ev, %{n}_od : vector<8xf16>, vector<8xf16> -> vector<16xf16>")
        P(f"{ind}%{n} = vector.fragment<rhs> %{n}_f {SH} : vector<16xf16>")

    def rows8(self, n, view, base, ind="    "):
        P = self
        for e in range(8):
            P(f"{ind}%{n}_a{e} = index.add {base}, {self.ci(2 * e)} : index")
            P(f"{ind}%{n}_{e} = view.load {view}[%{n}_a{e}] : view<{CN}xf32> -> f32")
        P(f"{ind}%{n} = vector.from_elements {', '.join(f'%{n}_{e}' for e in range(8))} : {V8}")


def preamble(P, name, threads, waves, grid_y, extra_args, out_arg):
    args = ["h", "t", "ns", "hq", "hk", "rq3", "rk3", "q1", "q2", "q3", "kk1", "kk2", "kk3", "v1", "v2", "v3",
            "g1", "g2", "g3", "b1", "b2", "b3", "st3", "q_span", "k_span", "v_span", "g_span", "b_span", "s_span", "d_span", "nch", "tp_nh"]
    P(f'kernel.def target(@ggml_wave32) export("{name}") @{name}(%h_wl: index, %ns_wl: index) {{')
    P("  %c1 = index.constant 1 : index")
    P(f"  %gy = index.constant {grid_y} : index")
    P(f"  %nthreads = index.constant {threads} : index")
    P("  kernel.launch.config workgroups(%h_wl, %gy, %ns_wl) workgroup_size(%nthreads, %c1, %c1) : index")
    P("} launch(" + ", ".join(f"%{a}_in: index" for a in args) + ", %q_arg: buffer, %kin_arg: buffer, %vin_arg: buffer, %g_arg: buffer, %b_arg: buffer, %s_arg: buffer, %tp_arg: buffer, %dst_arg: buffer) {")
    P("  %q, %kin, %vin, %g, %b, %s, %tp, %dst = buffer.assume.noalias %q_arg, %kin_arg, %vin_arg, %g_arg, %b_arg, %s_arg, %tp_arg, %dst_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer")
    for a in args:
        lo = 1 if a in ("h", "t", "ns", "hq", "hk", "rq3", "rk3", "nch", "tp_nh") or a.endswith("span") else 0
        P(f"  %{a} = index.assume %{a}_in [range(%{a}_in, {lo}, 2147483647)] : index")
    P("  %head_id = kernel.workgroup.id<x> : index")
    P("  %vh = index.assume %head_id [lt(%head_id, %h)] : index")
    P("  %gy_id = kernel.workgroup.id<y> : index")
    P(f"  %gyi = index.assume %gy_id [range(%gy_id, 0, {grid_y - 1})] : index")
    P("  %seq_id = kernel.workgroup.id<z> : index")
    P("  %span_safe = index.assume %seq_id [lt(%seq_id, %ns)] : index")
    P("  %thread_id = kernel.workitem.id<x> : index")
    P(f"  %thread = index.assume %thread_id [range(%thread_id, 0, {threads - 1})] : index")
    P("  %wave_id = kernel.subgroup.id : index")
    P(f"  %wave = index.assume %wave_id [range(%wave_id, 0, {waves - 1})] : index")
    P("  %lane_id = kernel.subgroup.lane.id : index")
    P("  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index")
    P("  %zero = index.constant 0 : offset")
    P("  %zero_f = scalar.constant 0.0 : f32")
    P("  %one_f = scalar.constant 1.0 : f32")
    P("  %one_i32 = scalar.constant 1 : i32")
    P("  %k_min_len = index.constant 64 : index")
    P("  %mine = index.cmp uge, %t, %k_min_len : index")
    P("  scf.if %mine {")
    P("@@CONSTS@@")
    P("  %first = index.add %k0, %k0 : index")
    P("  %length = index.add %t, %k0 : index")
    P("  %tokens = index.add %t, %k0 : index")
    P("  %qin_view = buffer.view %q[%zero] : buffer -> view<[%q_span]xf32>")
    P("  %kin_view = buffer.view %kin[%zero] : buffer -> view<[%k_span]xf32>")
    P("  %vin_view = buffer.view %vin[%zero] : buffer -> view<[%v_span]xf32>")
    P("  %g_view = buffer.view %g[%zero] : buffer -> view<[%g_span]xf32>")
    P("  %b_view = buffer.view %b[%zero] : buffer -> view<[%b_span]xf32>")
    P("  %s_view = buffer.view %s[%zero] : buffer -> view<[%s_span]xf32>")
    P("  %d_view = buffer.view %dst[%zero] : buffer -> view<[%d_span]xf32>")
    P("  %q_lim = index.sub %q_span, %k8 : index")
    P("  %k_lim = index.sub %k_span, %k8 : index")
    P("  %v_lim = index.sub %v_span, %k8 : index")
    P("  %d_lim = index.sub %d_span, %k8 : index")
    P("  %tp_nf = index.div %tp_nh, %k2 : index")
    P("  %tp_lim4 = index.sub %tp_nh, %k3 : index")
    P("  %tp_lim8 = index.sub %tp_nh, %k7 : index")
    P("  %tp_h = buffer.view %tp[%zero] : buffer -> view<[%tp_nh]xf16>")
    P("  %tp_f = buffer.view %tp[%zero] : buffer -> view<[%tp_nf]xf32>")
    P("  %seq_slot0 = index.mul %span_safe, %nch : index")
    P("  %qscale_c = scalar.constant 0.08838834764831845 : f32")
    P("  %zero8 = vector.splatf 0.0 : vector<8xf32>")
    P("  %zero16 = vector.splati 0 : vector<16xi32>")
    P("  %init = vector.fragment<init> %zero8 shape [%k16, %k16] : vector<8xf32>")
    P("  %iq1 = index.rem %vh, %hq : index")
    P("  %ik1 = index.rem %vh, %hk : index")
    P("  %iq3 = index.div %span_safe, %rq3 : index")
    P("  %ik3 = index.div %span_safe, %rk3 : index")
    P("  %qb_a = index.mul %iq1, %q1 : index")
    P("  %qb_b = index.mul %iq3, %q3 : index")
    P("  %qcol_base = index.add %qb_a, %qb_b : index")
    P("  %kb_a = index.mul %ik1, %kk1 : index")
    P("  %kb_b = index.mul %ik3, %kk3 : index")
    P("  %kcol_base = index.add %kb_a, %kb_b : index")
    P("  %vb_a = index.mul %vh, %v1 : index")
    P("  %vb_b = index.mul %span_safe, %v3 : index")
    P("  %vcol_base = index.add %vb_a, %vb_b : index")
    P("  %gb_a = index.mul %vh, %g1 : index")
    P("  %gb_b = index.mul %span_safe, %g3 : index")
    P("  %gcol_base = index.add %gb_a, %gb_b : index")
    P("  %bb_a = index.mul %vh, %b1 : index")
    P("  %bb_b = index.mul %span_safe, %b3 : index")
    P("  %bcol_base = index.add %bb_a, %bb_b : index")
    P("  %lane_row = index.rem %lane, %k16 : index")
    P("  %lane_half = index.div %lane, %k16 : index")
    P(f"  %head_cols = index.mul %vh, %k{DV} : index")
    P("  %hi_half = index.cmp ne, %lane_half, %k0 : index")
    P("  %exchange = scalar.constant 16 : i32")
    P("  %width = scalar.constant 32 : i32")
    P("  %two_i32 = scalar.constant 2 : i32")
    P("  %len_r = index.add %length, %k31 : index")
    P(f"  %nchunks = index.div %len_r, %k{CN} : index")


def lds(P, name, nbytes, view):
    P(f"  %{name}_bytes = index.constant {nbytes} : offset")
    P(f"  %{name}_buf = buffer.alloca<workgroup> align(16) %{name}_bytes : buffer")
    P(f"  %{name}_view = buffer.view %{name}_buf[%zero] : buffer -> {view}")


def slot_offsets(P, ind="    "):
    P(f"{ind}%c0tok = index.mul %ci, {P.ci(CN)} : index")
    P(f"{ind}%rem = index.sub %length, %c0tok : index")
    P(f"{ind}%m = index.min %rem, {P.ci(CN)} : index")
    P(f"{ind}%vbase_tok = index.add %first, %c0tok : index")
    P(f"{ind}%slot = index.add %ci, %seq_slot0 : index")
    P(f"{ind}%slot_row = index.mul %slot, %h : index")
    P(f"{ind}%slot_hd = index.add %slot_row, %vh : index")
    P(f"{ind}%sbh = index.mul %slot_hd, {P.ci(SLOT_H)} : index")
    P(f"{ind}%sbf = index.mul %slot_hd, {P.ci(SLOT_F)} : index")


def stage_kq(P, threads, ind="    "):
    spt = threads // CN
    w = DK // spt
    nld = w // 8
    P(f"{ind}%srow_a = index.div %thread, {P.ci(spt)} : index")
    P(f"{ind}%srow = index.assume %srow_a [range(%srow_a, 0, {CN - 1})] : index")
    P(f"{ind}%spart = index.rem %thread, {P.ci(spt)} : index")
    P(f"{ind}%scol = index.mul %spart, {P.ci(w)} : index")
    P(f"{ind}%slive = index.cmp ult, %srow, %m : index")
    P(f"{ind}%stoff = index.add %c0tok, %srow : index")
    P(f"{ind}%stokc = scf.select %slive, %stoff, %c0tok : index")
    P(f"{ind}%stabs_v = index.add %first, %stokc : index")
    P(f"{ind}%stabs = index.assume %stabs_v [ge(%stabs_v, 0), lt(%stabs_v, %tokens)] : index")
    P(f"{ind}%kinv0 = scalar.addf %one_f, %zero_f : f32")
    P(f"{ind}%qinv0 = scalar.addf %one_f, %zero_f : f32")
    P(f"{ind}%qinv1 = scalar.mulf %qinv0, %qscale_c : f32")
    P(f"{ind}%kinv = scf.select %slive, %kinv0, %zero_f : f32")
    P(f"{ind}%qinv = scf.select %slive, %qinv1, %zero_f : f32")
    P(f"{ind}%kinv_v = vector.splat %kinv : {V8}")
    P(f"{ind}%qinv_v = vector.splat %qinv : {V8}")
    for j in range(nld):
        for nm, base, sc, dst in (("k", "%kcol_base", "%kinv_v", "%kh_view"), ("q", "%qcol_base", "%qinv_v", "%q_view")):
            P(f"{ind}%{nm}lc{j}_a = index.add %scol, {P.ci(8 * j)} : index")
            vw, st, lim = ("%kin_view", "%kk2", "%k_lim") if nm == "k" else ("%qin_view", "%q2", "%q_lim")
            P(f"{ind}%{nm}rt{j} = index.mul %stabs, {st} : index")
            P(f"{ind}%{nm}rb{j} = index.add {base}, %{nm}rt{j} : index")
            P(f"{ind}%{nm}gc{j}_a = index.add %{nm}rb{j}, %{nm}lc{j}_a : index")
            P(f"{ind}%{nm}gc{j} = index.assume %{nm}gc{j}_a [ge(%{nm}gc{j}_a, 0), le(%{nm}gc{j}_a, {lim})] : index")
            P(f"{ind}%{nm}r{j} = vector.load {vw}[%{nm}gc{j}] : view<[{'%k_span' if nm == 'k' else '%q_span'}]xf32> -> {V8}")
            P(f"{ind}%{nm}n{j} = vector.mulf %{nm}r{j}, {sc} : {V8}")
            P(f"{ind}%{nm}h{j} = vector.fptrunc %{nm}n{j} : {V8} to vector<8xf16>")
            P(f"{ind}vector.store %{nm}h{j}, {dst}[%srow, %{nm}lc{j}_a] : vector<8xf16>, view<{CN}x{KHS}xf16>")


def gen_prep():
    P = Emit()
    threads, waves, gy = 256, 8, 64
    preamble(P, "ggml_gdn_chunk_prep_f32", threads, waves, gy, "", "%tp")
    lds(P, "kh", CN * KHS * 2, f"view<{CN}x{KHS}xf16>")
    P(f"  %kh_tl = encoding.layout.strided [1, {KHS}] : encoding<layout>")
    P(f"  %kh_t = buffer.view %kh_buf[%zero] : buffer -> view<{KHS}x{CN}xf16, %kh_tl>")
    lds(P, "q", CN * KHS * 2, f"view<{CN}x{KHS}xf16>")
    lds(P, "a", CN * CN * 4, f"view<{CN}x{CN}xf32>")
    lds(P, "p", CN * TS * 2, f"view<{CN}x{TS}xf16>")
    lds(P, "t", CN * TS * 2, f"view<{CN}x{TS}xf16>")
    P("  %sc_bytes = index.constant 1024 : offset")
    P("  %sc_buf = buffer.alloca<workgroup> align(16) %sc_bytes : buffer")
    P("  %o1 = index.constant 128 : offset")
    P("  %o3 = index.constant 384 : offset")
    P("  %o5 = index.constant 512 : offset")
    P(f"  %g_s = buffer.view %sc_buf[%zero] : buffer -> view<{CN}xf32>")
    P(f"  %gc_s = buffer.view %sc_buf[%o1] : buffer -> view<{CN}xf32>")
    P(f"  %beta_s = buffer.view %sc_buf[%o3] : buffer -> view<{CN}xf32>")
    P("  %zero_cell = buffer.view %sc_buf[%o5] : buffer -> view<16xi32>")
    P("  %thread_is0 = index.cmp eq, %thread, %k0 : index")
    P("  scf.if %thread_is0 {")
    P("    vector.store %zero16, %zero_cell[%k0] : vector<16xi32>, view<16xi32>")
    P("  }")
    P.bar("  ")
    P("  %zero_i32 = view.load %zero_cell[%k0] : view<16xi32> -> i32")
    P(f"  scf.for %ci = [%gyi to %nchunks step {P.ci(gy)}] {{")
    slot_offsets(P)
    stage_kq(P, threads)
    P("    %is_p0 = index.cmp eq, %spart, %k0 : index")
    P("    scf.if %is_p0 {")
    P("      %pg_a = index.mul %stabs, %g2 : index")
    P("      %pg_b = index.add %gcol_base, %pg_a : index")
    P("      %pg = index.assume %pg_b [ge(%pg_b, 0), lt(%pg_b, %g_span)] : index")
    P("      %pb_a = index.mul %stabs, %b2 : index")
    P("      %pb_b = index.add %bcol_base, %pb_a : index")
    P("      %pbi = index.assume %pb_b [ge(%pb_b, 0), lt(%pb_b, %b_span)] : index")
    P("      %gate = view.load %g_view[%pg] : view<[%g_span]xf32> -> f32")
    P("      %bt = view.load %b_view[%pbi] : view<[%b_span]xf32> -> f32")
    P("      %g_live = scf.select %slive, %gate, %zero_f : f32")
    P("      %bt_live = scf.select %slive, %bt, %zero_f : f32")
    P(f"      view.store %g_live, %g_s[%srow] : f32, view<{CN}xf32>")
    P(f"      view.store %bt_live, %beta_s[%srow] : f32, view<{CN}xf32>")
    P("    }")
    P.bar()
    P(f"    %tcn = index.cmp ult, %thread, {P.ci(CN)} : index")
    P("    scf.if %tcn {")
    P(f"      %tt = index.assume %thread [range(%thread, 0, {CN - 1})] : index")
    acc = "%zero_f"
    for q4 in range(CN // 4):
        P(f"      %gsq{q4} = vector.load %g_s[{P.ci(4 * q4)}] : view<{CN}xf32> -> vector<4xf32>")
        for e in range(4):
            j = 4 * q4 + e
            P(f"      %gse{j} = vector.extract %gsq{q4}[{e}] : vector<4xf32> -> f32")
            P(f"      %gsl{j} = index.cmp ule, {P.ci(j)}, %tt : index")
            P(f"      %gsm{j} = scf.select %gsl{j}, %gse{j}, %zero_f : f32")
            P(f"      %gsa{j} = scalar.addf {acc}, %gsm{j} : f32")
            acc = f"%gsa{j}"
    P(f"      %gc = scalar.addf {acc}, %zero_f : f32")
    P(f"      view.store %gc, %gc_s[%tt] : f32, view<{CN}xf32>")
    P("    }")
    P.bar()
    P(f"    %tq = index.rem %wave, {P.ci(NT * NT)} : index")
    P(f"    %tmt = index.div %tq, {P.ci(NT)} : index")
    P(f"    %tnt = index.rem %tq, {P.ci(NT)} : index")
    P("    %tr = index.mul %tmt, %k16 : index")
    P("    %tc = index.mul %tnt, %k16 : index")
    P("    %rb_v = index.add %tr, %lane_half : index")
    P(f"    %rb = index.assume %rb_v [range(%rb_v, 0, {CN - 15})] : index")
    P("    %cj_v = index.add %tc, %lane_row : index")
    P(f"    %cj = index.assume %cj_v [range(%cj_v, 0, {CN - 1})] : index")
    P("    %rb_i = index.cast %rb : index to i32")
    P("    %cj_i = index.cast %cj : index to i32")
    P("    %rows = vector.iota %rb_i step %two_i32 : vector<8xi32>")
    P("    %colv = vector.splat %cj_i : vector<8xi32>")
    P.rows8("gci", "%gc_s", "%rb")
    P(f"    %gcj_s = view.load %gc_s[%cj] : view<{CN}xf32> -> f32")
    P(f"    %gcj = vector.splat %gcj_s : {V8}")
    P(f"    %dg = vector.subf %gci, %gcj : {V8}")
    P(f"    %dec = vector.expf<afn> %dg : {V8}")
    P("    %is_kk = index.cmp ult, %wave, %k4 : index")
    P("    scf.if %is_kk {")
    prev = "%init"
    for kb in range(8):
        P(f"      %kkl{kb} = vector.fragment.load<lhs> %kh_view[%tr, {P.ci(16 * kb)}] {SH} : view<{CN}x{KHS}xf16> -> {FH}")
        P(f"      %kkr{kb} = vector.fragment.load<rhs> %kh_t[{P.ci(16 * kb)}, %tc] {SH} : view<{KHS}x{CN}xf16, %kh_tl> -> {FH}")
        P(f"      %kk{kb} = vector.mma %kkl{kb}, %kkr{kb}, {prev} : {FH}, {FH}, {V8}")
        prev = f"%kk{kb}"
    P.rows8("bti", "%beta_s", "%rb", "      ")
    P("      %lts = vector.cmpi sgt, %rows, %colv : vector<8xi32> -> vector<8xi1>")
    P(f"      %kkd = vector.mulf {prev}, %dec : {V8}")
    P(f"      %kkb = vector.mulf %kkd, %bti : {V8}")
    P(f"      %kkn = vector.subf %zero8, %kkb : {V8}")
    P(f"      %av = vector.select %lts, %kkn, %zero8 : {V8}")
    P(f"      vector.fragment.store<result> %av, %a_view[%tr, %tc] {SH} : {V8}, view<{CN}x{CN}xf32>")
    P("    } else {")
    prev = "%init"
    for kb in range(8):
        P(f"      %qkl{kb} = vector.fragment.load<lhs> %q_view[%tr, {P.ci(16 * kb)}] {SH} : view<{CN}x{KHS}xf16> -> {FH}")
        P(f"      %qkr{kb} = vector.fragment.load<rhs> %kh_t[{P.ci(16 * kb)}, %tc] {SH} : view<{KHS}x{CN}xf16, %kh_tl> -> {FH}")
        P(f"      %qk{kb} = vector.mma %qkl{kb}, %qkr{kb}, {prev} : {FH}, {FH}, {V8}")
        prev = f"%qk{kb}"
    P("      %les = vector.cmpi sge, %rows, %colv : vector<8xi32> -> vector<8xi1>")
    P(f"      %qkd = vector.mulf {prev}, %dec : {V8}")
    P(f"      %pv = vector.select %les, %qkd, %zero8 : {V8}")
    P(f"      vector.fragment.store<result> %pv, %p_view[%tr, %tc] {SH} : {V8}, view<{CN}x{TS}xf16>")
    P("    }")
    P.bar()
    P("    scf.if %tcn {")
    P(f"      %cc = index.assume %thread [range(%thread, 0, {CN - 1})] : index")
    dep = 2
    for i in range(CN):
        P(f"      %oh{i} = index.cmp eq, %cc, {P.ci(i)} : index")
        P(f"      %tv{i}_0 = scf.select %oh{i}, %one_f, %zero_f : f32")
        if i >= dep:
            P(f"      %db{i} = scalar.bitcast %T{i - dep} : f32 to i32")
            P(f"      %dz{i} = scalar.andi %db{i}, %zero_i32 : i32")
            P(f"      %dx{i} = index.cast %dz{i} : i32 to index")
            P(f"      %rv{i} = index.add {P.ci(i)}, %dx{i} : index")
            P(f"      %rw{i} = index.assume %rv{i} [range(%rv{i}, 0, {CN - 1})] : index")
            row = f"%rw{i}"
        else:
            row = P.ci(i)
        acc = f"%tv{i}_0"
        nfull = i // 4
        parts = [acc, "%zero_f", "%zero_f", "%zero_f"] if i >= 8 else None
        for g in range(nfull):
            P(f"      %ar{i}_{g} = vector.load %a_view[{row}, {P.ci(4 * g)}] : view<{CN}x{CN}xf32> -> vector<4xf32>")
            for e in range(4):
                m_ = 4 * g + e
                P(f"      %ae{i}_{m_} = vector.extract %ar{i}_{g}[{e}] : vector<4xf32> -> f32")
                if parts:
                    P(f"      %tf{i}_{m_} = scalar.fmaf %ae{i}_{m_}, %T{m_}, {parts[e]} : f32")
                    parts[e] = f"%tf{i}_{m_}"
                else:
                    P(f"      %tf{i}_{m_} = scalar.fmaf %ae{i}_{m_}, %T{m_}, {acc} : f32")
                    acc = f"%tf{i}_{m_}"
        for m_ in range(4 * nfull, i):
            P(f"      %ae{i}_{m_} = view.load %a_view[{row}, {P.ci(m_)}] : view<{CN}x{CN}xf32> -> f32")
            if parts:
                P(f"      %tf{i}_{m_} = scalar.fmaf %ae{i}_{m_}, %T{m_}, {parts[m_ % 4]} : f32")
                parts[m_ % 4] = f"%tf{i}_{m_}"
            else:
                P(f"      %tf{i}_{m_} = scalar.fmaf %ae{i}_{m_}, %T{m_}, {acc} : f32")
                acc = f"%tf{i}_{m_}"
        if parts:
            P(f"      %ts{i}_a = scalar.addf {parts[0]}, {parts[1]} : f32")
            P(f"      %ts{i}_b = scalar.addf {parts[2]}, {parts[3]} : f32")
            P(f"      %ts{i}_c = scalar.addf %ts{i}_a, %ts{i}_b : f32")
            acc = f"%ts{i}_c"
        P(f"      %T{i} = scalar.addf {acc}, %zero_f : f32")
        P(f"      %T{i}h = scalar.fptrunc %T{i} : f32 to f16")
        P(f"      view.store %T{i}h, %t_view[{P.ci(i)}, %cc] : f16, view<{CN}x{TS}xf16>")
    P("    }")
    P.bar()
    P("    %wr_row_a = index.div %thread, %k8 : index")
    P(f"    %wr_row = index.assume %wr_row_a [range(%wr_row_a, 0, {CN - 1})] : index")
    P("    %wr_q = index.rem %thread, %k8 : index")
    P("    %wr_col = index.mul %wr_q, %k4 : index")
    P(f"    %wr_lin_a = index.mul %wr_row, {P.ci(CN)} : index")
    P("    %wr_lin = index.add %wr_lin_a, %wr_col : index")
    P("    %wr_t_a = index.add %sbh, %wr_lin : index")
    P("    %wr_t = index.assume %wr_t_a [ge(%wr_t_a, 0), lt(%wr_t_a, %tp_lim4)] : index")
    P(f"    %wr_p_a = index.add %sbh, {P.ci(CN * CN)} : index")
    P("    %wr_p_b = index.add %wr_p_a, %wr_lin : index")
    P("    %wr_p = index.assume %wr_p_b [ge(%wr_p_b, 0), lt(%wr_p_b, %tp_lim4)] : index")
    P(f"    %wtv = vector.load %t_view[%wr_row, %wr_col] : view<{CN}x{TS}xf16> -> vector<4xf16>")
    P(f"    %wpv = vector.load %p_view[%wr_row, %wr_col] : view<{CN}x{TS}xf16> -> vector<4xf16>")
    P("    vector.store %wtv, %tp_h[%wr_t] : vector<4xf16>, view<[%tp_nh]xf16>")
    P("    vector.store %wpv, %tp_h[%wr_p] : vector<4xf16>, view<[%tp_nh]xf16>")
    P("    scf.if %tcn {")
    P(f"      %tt2 = index.assume %thread [range(%thread, 0, {CN - 1})] : index")
    P(f"      %wgc = view.load %gc_s[%tt2] : view<{CN}xf32> -> f32")
    P(f"      %wbt = view.load %beta_s[%tt2] : view<{CN}xf32> -> f32")
    P(f"      %wgo_a = index.add %sbf, {P.ci(2 * CN * CN // 2)} : index")
    P("      %wgo_b = index.add %wgo_a, %tt2 : index")
    P("      %wgo = index.assume %wgo_b [ge(%wgo_b, 0), lt(%wgo_b, %tp_nf)] : index")
    P(f"      %wbo_a = index.add %wgo, {P.ci(CN)} : index")
    P("      %wbo = index.assume %wbo_a [ge(%wbo_a, 0), lt(%wbo_a, %tp_nf)] : index")
    P("      view.store %wgc, %tp_f[%wgo] : f32, view<[%tp_nf]xf32>")
    P("      view.store %wbt, %tp_f[%wbo] : f32, view<[%tp_nf]xf32>")
    P("    }")
    P.bar()
    P("  }")
    P("  }")
    P("  kernel.return")
    P("}")
    return P


def gen_split():
    P = Emit()
    threads = 32 * (VCOLS // 16)
    waves = threads // 32
    spt = threads // CN
    w = DK // spt
    nld = w // 8
    vw = VCOLS // spt
    nv = vw // 8
    tw = CN // spt
    preamble(P, "ggml_gdn_chunk_split_f32", threads, waves, VSPLIT, ", %tp: buffer", "%out")
    if GATE:
        assert VSPLIT == 1 and spt == 8
    P("  %attn_a = index.mul %h, %t : index")
    P("  %attn_b = index.mul %attn_a, %ns : index")
    P(f"  %attn_elems = index.mul %attn_b, {P.ci(DV)} : index")
    P("  %st_seq = index.mul %span_safe, %st3 : index")
    P("  %so_seq_a = index.mul %span_safe, %h : index")
    P(f"  %so_seq_b = index.mul %so_seq_a, {P.ci(DV * DK)} : index")
    P("  %so_seq = index.add %so_seq_b, %attn_elems : index")
    P(f"  %wg_col = index.mul %gyi, {P.ci(VCOLS)} : index")
    P("  %wave_col = index.mul %wave, %k16 : index")
    P("  %lcol = index.add %wave_col, %lane_row : index")
    P(f"  %lcol_r = index.assume %lcol [range(%lcol, 0, {VCOLS - 1})] : index")
    P("  %dv_a = index.add %wg_col, %lcol_r : index")
    P(f"  %dv = index.assume %dv_a [range(%dv_a, 0, {DV - 1})] : index")
    P("  %ocol_l = index.add %head_cols, %dv : index")
    P("  %srow_dv = index.add %head_cols, %dv : index")
    P(f"  %sidx0 = index.mul %srow_dv, {P.ci(DK)} : index")
    P("  %sidx_m = index.add %sidx0, %lane_half : index")
    P("  %sidx_l = index.add %sidx_m, %st_seq : index")
    P("  %soidx_l = index.add %sidx_m, %so_seq : index")
    P("  %vcol_wg = index.add %vcol_base, %wg_col : index")
    P(f"  %srow_a = index.div %thread, {P.ci(spt)} : index")
    P(f"  %srow = index.assume %srow_a [range(%srow_a, 0, {CN - 1})] : index")
    P(f"  %spart = index.rem %thread, {P.ci(spt)} : index")
    P(f"  %scol = index.mul %spart, {P.ci(w)} : index")
    P(f"  %vlc = index.mul %spart, {P.ci(vw)} : index")
    P(f"  %tlc = index.mul %spart, {P.ci(tw)} : index")
    P(f"  %tlin_a = index.mul %srow, {P.ci(CN)} : index")
    P("  %tlin = index.add %tlin_a, %tlc : index")
    P(f"  %sg_lo = index.rem %thread, {P.ci(2 * CN)} : index")
    P(f"  %sg_isg = index.cmp ult, %thread, {P.ci(CN)} : index")
    P(f"  %sg_isb_a = index.cmp ult, %thread, {P.ci(2 * CN)} : index")
    P("  %sg_isb = scalar.xori %sg_isb_a, %sg_isg : i1")
    P("  %last_chunk = index.sub %nchunks, %k1 : index")
    lds(P, "kh", CN * KHS * 2, f"view<{CN}x{KHS}xf16>")
    P(f"  %kh_tl = encoding.layout.strided [1, {KHS}] : encoding<layout>")
    P(f"  %kh_t = buffer.view %kh_buf[%zero] : buffer -> view<{KHS}x{CN}xf16, %kh_tl>")
    lds(P, "q", CN * KHS * 2, f"view<{CN}x{KHS}xf16>")
    lds(P, "v", CN * VS * 4, f"view<{CN}x{VS}xf32>")
    lds(P, "t", CN * TS * 2, f"view<{CN}x{TS}xf16>")
    lds(P, "p", CN * TS * 2, f"view<{CN}x{TS}xf16>")
    if KDT:
        lds(P, "kdt", DK * TS * 2, f"view<{DK}x{TS}xf16>")
    P("  %sc_bytes = index.constant 256 : offset")
    P("  %sc_buf = buffer.alloca<workgroup> align(16) %sc_bytes : buffer")
    P("  %o1 = index.constant 128 : offset")
    P(f"  %gc_s = buffer.view %sc_buf[%zero] : buffer -> view<{CN}xf32>")
    P(f"  %beta_s = buffer.view %sc_buf[%o1] : buffer -> view<{CN}xf32>")

    pf_names, pf_types = [], []

    def load(x, cv, ind):
        P(f"{ind}%{x}c0tok = index.mul {cv}, {P.ci(CN)} : index")
        P(f"{ind}%{x}rem = index.sub %length, %{x}c0tok : index")
        P(f"{ind}%{x}m = index.min %{x}rem, {P.ci(CN)} : index")
        P(f"{ind}%{x}vbase = index.add %first, %{x}c0tok : index")
        P(f"{ind}%{x}slot = index.add {cv}, %seq_slot0 : index")
        P(f"{ind}%{x}slot_row = index.mul %{x}slot, %h : index")
        P(f"{ind}%{x}slot_hd = index.add %{x}slot_row, %vh : index")
        P(f"{ind}%{x}sbh = index.mul %{x}slot_hd, {P.ci(SLOT_H)} : index")
        P(f"{ind}%{x}sbf = index.mul %{x}slot_hd, {P.ci(SLOT_F)} : index")
        P(f"{ind}%{x}slive = index.cmp ult, %srow, %{x}m : index")
        P(f"{ind}%{x}stoff = index.add %{x}c0tok, %srow : index")
        P(f"{ind}%{x}stokc = scf.select %{x}slive, %{x}stoff, %{x}c0tok : index")
        P(f"{ind}%{x}stabs_v = index.add %first, %{x}stokc : index")
        if "samerows" in ABL:
            P(f"{ind}%{x}stabs_s = index.add %first, %srow : index")
            P(f"{ind}%{x}stabs = index.assume %{x}stabs_s [ge(%{x}stabs_s, 0), lt(%{x}stabs_s, %tokens)] : index")
        else:
            P(f"{ind}%{x}stabs = index.assume %{x}stabs_v [ge(%{x}stabs_v, 0), lt(%{x}stabs_v, %tokens)] : index")
        names = []
        if ("noload" in ABL or "noxload" in ABL or "notpload" in ABL) and x == "n_":
            P(f"{ind}%{x}bz = scalar.fptrunc %zero_f : f32 to bf16")
            P(f"{ind}%{x}hz = scalar.fptrunc %zero_f : f32 to f16")
        if ("noload" in ABL or "noxload" in ABL) and x == "n_":
            P(f"{ind}%{x}kinv0 = scalar.addf %one_f, %zero_f : f32")
            P(f"{ind}%{x}qinv0 = scalar.addf %one_f, %zero_f : f32")
        else:
            P(f"{ind}%{x}kinv0 = scalar.addf %one_f, %zero_f : f32")
            P(f"{ind}%{x}qinv0 = scalar.addf %one_f, %zero_f : f32")
        NL = "noload" in ABL and x == "n_"
        NX = (NL or "noxload" in ABL) and x == "n_"
        NT_ = (NL or "notpload" in ABL) and x == "n_"
        names += [(f"%{x}kinv0", "f32"), (f"%{x}qinv0", "f32")]
        for j in range(nld):
            for nm, base in (("k", "%kcol_base"), ("q", "%qcol_base")):
                P(f"{ind}%{x}{nm}lc{j} = index.add %scol, {P.ci(8 * j)} : index")
                vw, st, lim, sp = ("%kin_view", "%kk2", "%k_lim", "%k_span") if nm == "k" else ("%qin_view", "%q2", "%q_lim", "%q_span")
                P(f"{ind}%{x}{nm}rt{j} = index.mul %{x}stabs, {st} : index")
                P(f"{ind}%{x}{nm}rb{j} = index.add {base}, %{x}{nm}rt{j} : index")
                P(f"{ind}%{x}{nm}gc{j}_a = index.add %{x}{nm}rb{j}, %{x}{nm}lc{j} : index")
                P(f"{ind}%{x}{nm}gc{j} = index.assume %{x}{nm}gc{j}_a [ge(%{x}{nm}gc{j}_a, 0), le(%{x}{nm}gc{j}_a, {lim})] : index")
                P(f"{ind}%{x}{nm}r{j} = vector.load {vw}[%{x}{nm}gc{j}] : view<[{sp}]xf32> -> {V8}")
                names.append((f"%{x}{nm}r{j}", V8))
        for j in range(nv):
            P(f"{ind}%{x}vlc{j} = index.add %vlc, {P.ci(8 * j)} : index")
            P(f"{ind}%{x}vrt{j} = index.mul %{x}stabs, %v2 : index")
            P(f"{ind}%{x}vrb{j} = index.add %vcol_wg, %{x}vrt{j} : index")
            P(f"{ind}%{x}vgc{j}_a = index.add %{x}vrb{j}, %{x}vlc{j} : index")
            P(f"{ind}%{x}vgc{j} = index.assume %{x}vgc{j}_a [ge(%{x}vgc{j}_a, 0), le(%{x}vgc{j}_a, %v_lim)] : index")
            P(f"{ind}%{x}vr{j} = vector.load %vin_view[%{x}vgc{j}] : view<[%v_span]xf32> -> {V8}")
            names.append((f"%{x}vr{j}", V8))
        P(f"{ind}%{x}tgt_a = index.add %{x}sbh, %tlin : index")
        P(f"{ind}%{x}tgt = index.assume %{x}tgt_a [ge(%{x}tgt_a, 0), lt(%{x}tgt_a, %tp_lim8)] : index")
        P(f"{ind}%{x}tgp_a = index.add %{x}tgt_a, {P.ci(CN * CN)} : index")
        P(f"{ind}%{x}tgp = index.assume %{x}tgp_a [ge(%{x}tgp_a, 0), lt(%{x}tgp_a, %tp_lim8)] : index")
        if NT_:
            P(f"{ind}%{x}ttv = vector.splat %{x}hz : vector<{tw}xf16>")
            P(f"{ind}%{x}tpv = vector.splat %{x}hz : vector<{tw}xf16>")
        else:
            P(f"{ind}%{x}ttv = vector.load %tp_h[%{x}tgt] : view<[%tp_nh]xf16> -> vector<{tw}xf16>")
            P(f"{ind}%{x}tpv = vector.load %tp_h[%{x}tgp] : view<[%tp_nh]xf16> -> vector<{tw}xf16>")
        names += [(f"%{x}ttv", f"vector<{tw}xf16>"), (f"%{x}tpv", f"vector<{tw}xf16>")]
        P(f"{ind}%{x}sgo_a = index.add %{x}sbf, {P.ci(CN * CN)} : index")
        P(f"{ind}%{x}sgo_b = index.add %{x}sgo_a, %sg_lo : index")
        P(f"{ind}%{x}sgo = index.assume %{x}sgo_b [ge(%{x}sgo_b, 0), lt(%{x}sgo_b, %tp_nf)] : index")
        P(f"{ind}%{x}sgv = scalar.addf %zero_f, %zero_f : f32" if NT_ else f"{ind}%{x}sgv = view.load %tp_f[%{x}sgo] : view<[%tp_nf]xf32> -> f32")
        names.append((f"%{x}sgv", "f32"))
        return names

    ist = ", ".join(f"%ist{kb}" for kb in range(8))
    v8s = ", ".join([V8] * 8)
    P("  %never = index.cmp ult, %t, %k0 : index")
    P(f"  {ist} = scf.if %never -> ({v8s}) {{")
    P(f"    scf.yield {', '.join(['%zero8'] * 8)} : {v8s}")
    P("  } else {")
    for kb in range(8):
        for e in range(8):
            P(f"    %sk{kb}_{e}_a = index.add %sidx_l, {P.ci(16 * kb + 2 * e)} : index")
            P(f"    %sk{kb}_{e} = index.assume %sk{kb}_{e}_a [ge(%sk{kb}_{e}_a, 0), lt(%sk{kb}_{e}_a, %s_span)] : index")
            P(f"    %sl{kb}_{e} = view.load %s_view[%sk{kb}_{e}] : view<[%s_span]xf32> -> f32")
        P(f"    %sl{kb} = vector.from_elements {', '.join(f'%sl{kb}_{e}' for e in range(8))} : {V8}")
    P(f"    scf.yield {', '.join(f'%sl{kb}' for kb in range(8))} : {v8s}")
    P("  }")
    pro = load("p0_", "%k0", "  ")
    cur = [f"%c_{n[1:].split('_', 1)[1]}" for n, _ in pro]
    carried = ", ".join([f"%s{kb} = %ist{kb} : {V8}" for kb in range(8)] + [f"{c} = {n} : {t}" for c, (n, t) in zip(cur, pro)])
    rtypes = ", ".join([V8] * 8 + [t for _, t in pro])
    outs = ", ".join([f"%fin{kb}" for kb in range(8)] + [f"%fpf{i}" for i in range(len(pro))])
    sched = os.environ.get("GDN_SPLIT_SCHED", "recurrence")
    sch = {"recurrence": " unroll(%k2) schedule(recurrence)", "pipe2": " pipeline(%k2)", "": ""}[sched]
    P(f"  {outs} = scf.for %ci = [%k0 to %nchunks step %k1]({carried}) -> ({rtypes}){sch} {{")
    cn = dict(zip([n for n, _ in pro], cur))
    def C(nm):
        return cn[f"%p0_{nm}"]
    P(f"    %c0tok = index.mul %ci, {P.ci(CN)} : index")
    P("    %rem = index.sub %length, %c0tok : index")
    P(f"    %m = index.min %rem, {P.ci(CN)} : index")
    P("    %vbase_tok = index.add %first, %c0tok : index")
    P("    %slive = index.cmp ult, %srow, %m : index")
    P(f"    %qinv1 = scalar.mulf {C('qinv0')}, %qscale_c : f32")
    P(f"    %kinv = scf.select %slive, {C('kinv0')}, %zero_f : f32")
    P("    %qinv = scf.select %slive, %qinv1, %zero_f : f32")
    P(f"    %kinv_v = vector.splat %kinv : {V8}")
    P(f"    %qinv_v = vector.splat %qinv : {V8}")
    for j in range(nld):
        for nm, sc, dst in (("k", "%kinv_v", "%kh_view"), ("q", "%qinv_v", "%q_view")):
            P(f"    %{nm}lc{j} = index.add %scol, {P.ci(8 * j)} : index")
            P(f"    %{nm}x{j} = vector.addf {C(f'{nm}r{j}')}, %zero8 : {V8}")
            P(f"    %{nm}n{j} = vector.mulf %{nm}x{j}, {sc} : {V8}")
            P(f"    %{nm}h{j} = vector.fptrunc %{nm}n{j} : {V8} to vector<8xf16>")
            if "nolds" not in ABL:
                P(f"    vector.store %{nm}h{j}, {dst}[%srow, %{nm}lc{j}] : vector<8xf16>, view<{CN}x{KHS}xf16>")
            if KDT and nm == "k":
                for e in range(8):
                    P(f"    %kte{j}_{e} = vector.extract %kh{j}[{e}] : vector<8xf16> -> f16")
                    P(f"    %ktr{j}_{e} = index.add %klc{j}, {P.ci(e)} : index")
                    P(f"    view.store %kte{j}_{e}, %kdt_view[%ktr{j}_{e}, %srow] : f16, view<{DK}x{TS}xf16>")
    for j in range(nv):
        P(f"    %vlc{j} = index.add %vlc, {P.ci(8 * j)} : index")
        P(f"    %vx{j} = vector.addf {C(f'vr{j}')}, %zero8 : {V8}")
        if "nolds" not in ABL:
            P(f"    vector.store %vx{j}, %v_view[%srow, %vlc{j}] : {V8}, view<{CN}x{VS}xf32>")
    if "nolds" not in ABL:
        P(f"    vector.store {C('ttv')}, %t_view[%srow, %tlc] : vector<{tw}xf16>, view<{CN}x{TS}xf16>")
        P(f"    vector.store {C('tpv')}, %p_view[%srow, %tlc] : vector<{tw}xf16>, view<{CN}x{TS}xf16>")
    P("    scf.if %sg_isg {")
    P(f"      %sgt = index.assume %thread [range(%thread, 0, {CN - 1})] : index")
    P(f"      view.store {C('sgv')}, %gc_s[%sgt] : f32, view<{CN}xf32>")
    P("    }")
    P("    scf.if %sg_isb {")
    P(f"      %sbt_a = index.sub %thread, {P.ci(CN)} : index")
    P(f"      %sbt = index.assume %sbt_a [range(%sbt_a, 0, {CN - 1})] : index")
    P(f"      view.store {C('sgv')}, %beta_s[%sbt] : f32, view<{CN}xf32>")
    P("    }")
    P.bar()
    P("    %ci_n_a = index.add %ci, %k1 : index")
    P("    %ci_n = index.min %ci_n_a, %last_chunk : index")
    nxt = load("n_", "%ci_n", "    ")
    P(f"    %gl = view.load %gc_s[{P.ci(CN - 1)}] : view<{CN}xf32> -> f32")
    P(f"    %glv = vector.splat %gl : {V8}")
    P("    %eg_last = scalar.expf<afn> %gl : f32")
    P(f"    %eg_v = vector.splat %eg_last : {V8}")
    for mt in range(NT):
        P(f"    %ri{mt}_v = index.add {P.ci(16 * mt)}, %lane_half : index")
        P(f"    %ri{mt} = index.assume %ri{mt}_v [range(%ri{mt}_v, 0, {CN - 15})] : index")
        P.rows8(f"bti_{mt}", "%beta_s", f"%ri{mt}")
        P.rows8(f"gci_{mt}", "%gc_s", f"%ri{mt}")
        P(f"    %egi_{mt} = vector.expf<afn> %gci_{mt} : {V8}")
        P(f"    %dgl_{mt} = vector.subf %glv, %gci_{mt} : {V8}")
        P(f"    %egl_{mt} = vector.expf<afn> %dgl_{mt} : {V8}")
    for kb in range(8):
        if "nop2" in ABL:
            if kb == 7:
                for mt in range(NT):
                    P(f"    %zk{mt}_7 = vector.fragment<init> %zero8 {SH} : {V8}")
                    P(f"    %zq{mt}_7 = vector.fragment<init> %zero8 {SH} : {V8}")
            continue
        P.to_rhs(f"sf{kb}", f"%s{kb}")
        for nmx, vwn in (("zk", "%kh_view"), ("zq", "%q_view")):
            for mt in range(NT):
                prev = "%init" if kb == 0 else f"%{nmx}{mt}_{kb - 1}"
                P(f"    %{nmx}l{mt}_{kb} = vector.fragment.load<lhs> {vwn}[{P.ci(16 * mt)}, {P.ci(16 * kb)}] {SH} : view<{CN}x{KHS}xf16> -> {FH}")
                P(f"    %{nmx}{mt}_{kb} = vector.mma %{nmx}l{mt}_{kb}, %sf{kb}, {prev} : {FH}, {FH}, {V8}")
    for mt in range(NT):
        els = []
        for e in range(8):
            P(f"    %vt{mt}_{e}_o = index.add %ri{mt}, {P.ci(2 * e)} : index")
            P(f"    %vv{mt}_{e} = view.load %v_view[%vt{mt}_{e}_o, %lcol_r] : view<{CN}x{VS}xf32> -> f32")
            els.append(f"%vv{mt}_{e}")
        P(f"    %vvec{mt} = vector.from_elements {', '.join(els)} : {V8}")
        P(f"    %ezk{mt} = vector.mulf %egi_{mt}, %zk{mt}_7 : {V8}")
        P(f"    %vmz{mt} = vector.subf %vvec{mt}, %ezk{mt} : {V8}")
        P(f"    %rr{mt} = vector.mulf %bti_{mt}, %vmz{mt} : {V8}")
        P.to_rhs(f"rf{mt}", f"%rr{mt}")
    for mt in range(NT):
        prev = "%init"
        for kt in range(mt + 1):
            P(f"    %tl{mt}_{kt} = vector.fragment.load<lhs> %t_view[{P.ci(16 * mt)}, {P.ci(16 * kt)}] {SH} : view<{CN}x{TS}xf16> -> {FH}")
            P(f"    %dd{mt}_{kt} = vector.mma %tl{mt}_{kt}, %rf{kt}, {prev} : {FH}, {FH}, {V8}")
            prev = f"%dd{mt}_{kt}"
        P.to_rhs(f"df{mt}", prev)
        P(f"    %dsc{mt} = vector.mulf {prev}, %egl_{mt} : {V8}")
        P.to_rhs(f"dfs{mt}", f"%dsc{mt}")
    for mt in range(NT):
        P(f"    %oi{mt} = vector.mulf %egi_{mt}, %zq{mt}_7 : {V8}")
        prev = f"%oi{mt}"
        for kt in range(mt + 1):
            P(f"    %pl{mt}_{kt} = vector.fragment.load<lhs> %p_view[{P.ci(16 * mt)}, {P.ci(16 * kt)}] {SH} : view<{CN}x{TS}xf16> -> {FH}")
            P(f"    %oo{mt}_{kt} = vector.mma %pl{mt}_{kt}, %df{kt}, {prev} : {FH}, {FH}, {V8}")
            prev = f"%oo{mt}_{kt}"
        P(f"    vector.fragment.store<result> {prev}, %v_view[{P.ci(16 * mt)}, %wave_col] {SH} : {V8}, view<{CN}x{VS}xf32>")
    for kb in range(8):
        P(f"    %sdv{kb} = vector.mulf %s{kb}, %eg_v : {V8}")
        P(f"    %sd{kb} = vector.fragment<init> %sdv{kb} {SH} : {V8}")
        prev = f"%sd{kb}"
        for kt in range(0 if "nop6" in ABL else NT):
            if KDT:
                P(f"    %ul{kb}_{kt} = vector.fragment.load<lhs> %kdt_view[{P.ci(16 * kb)}, {P.ci(16 * kt)}] {SH} : view<{DK}x{TS}xf16> -> {FH}")
            else:
                P(f"    %ul{kb}_{kt} = vector.fragment.load<lhs> %kh_t[{P.ci(16 * kb)}, {P.ci(16 * kt)}] {SH} : view<{KHS}x{CN}xf16, %kh_tl> -> {FH}")
            P(f"    %un{kb}_{kt} = vector.mma %ul{kb}_{kt}, %dfs{kt}, {prev} : {FH}, {FH}, {V8}")
            prev = f"%un{kb}_{kt}"
        P(f"    %sn{kb} = vector.addf {prev}, %zero8 : {V8}")
    P.bar()
    P("    %olive = index.cmp ult, %srow, %m : index")
    P("    %orow_a = index.add %vbase_tok, %srow : index")
    P("    %oseq = index.mul %span_safe, %t : index")
    P("    %orow_b = index.add %oseq, %orow_a : index")
    P("    %orow_c = index.mul %orow_b, %h : index")
    P("    %orow_d = index.add %orow_c, %vh : index")
    P(f"    %orow = index.mul %orow_d, {P.ci(DV)} : index")
    P("    %ocol_wg = index.add %orow, %wg_col : index")
    ostores = []
    for j in range(nv):
        P(f"    %olc{j} = index.add %vlc, {P.ci(8 * j)} : index")
        P(f"    %ogc{j}_a = index.add %ocol_wg, %olc{j} : index")
        P(f"    %ogc{j} = index.assume %ogc{j}_a [ge(%ogc{j}_a, 0), le(%ogc{j}_a, %d_lim)] : index")
        P(f"    %ofv{j} = vector.load %v_view[%srow, %olc{j}] : view<{CN}x{VS}xf32> -> {V8}")
        P(f"    %obv{j} = vector.fptrunc %ofv{j} : {V8} to vector<8xbf16>")
        if not GATE:
            ostores.append(f"      vector.store %ofv{j}, %d_view[%ogc{j}] : {V8}, view<[%d_span]xf32>")
    if GATE:
        P("    %orow_sv = scf.select %olive, %orow_a, %vbase_tok : index")
        P("    %orow_s = index.assume %orow_sv [ge(%orow_sv, 0), lt(%orow_sv, %tokens)] : index")
        P(f"    %z_view = buffer.view %z[%zero] : buffer -> view<[%tokens]x{HV * DV}xbf16>")
        P(f"    %nw_view = buffer.view %nw[%zero] : buffer -> view<{DV}xf32>")
        for j in range(nv):
            P(f"    %oxf{j} = vector.extf %obv{j} : vector<8xbf16> to {V8}")
            P(f"    %osq{j} = vector.mulf %oxf{j}, %oxf{j} : {V8}")
            P(f"    %ops{j} = vector.reduce<addf> %osq{j}, %zero_f : {V8}, f32")
        acc = "%ops0"
        for j in range(1, nv):
            P(f"    %opa{j} = scalar.addf {acc}, %ops{j} : f32")
            acc = f"%opa{j}"
        for i, sh in enumerate((1, 2, 4)):
            P(f"    %osh{i} = scalar.constant {sh} : i32")
            P(f"    %osp{i}, %osu{i} = kernel.subgroup.shuffle<xor> {acc}, %osh{i}, %width : f32, i32, i32")
            P(f"    %osa{i} = scalar.addf {acc}, %osp{i} : f32")
            acc = f"%osa{i}"
        P("    %o_inv_w = scalar.constant 0.0078125 : f32")
        P("    %o_eps = scalar.constant 9.9999999999999995e-07 : f32")
        P(f"    %omean = scalar.mulf {acc}, %o_inv_w : f32")
        P("    %obias = scalar.addf %omean, %o_eps : f32")
        P("    %oinv = scalar.rsqrtf<afn> %obias : f32")
        P(f"    %oinvv = vector.splat %oinv : {V8}")
        P(f"    %oone = vector.splatf 1.0 : {V8}")
        for j in range(nv):
            P(f"    %ow{j} = vector.load %nw_view[%olc{j}] : view<{DV}xf32> -> {V8}")
            P(f"    %ozb{j} = vector.load %z_view[%orow_s, %ogc{j}] : view<[%tokens]x{HV * DV}xbf16> -> vector<8xbf16>")
            P(f"    %oz{j} = vector.extf %ozb{j} : vector<8xbf16> to {V8}")
            P(f"    %oun{j} = vector.mulf %oxf{j}, %oinvv : {V8}")
            P(f"    %osc{j} = vector.mulf %oun{j}, %ow{j} : {V8}")
            P(f"    %ong{j} = vector.negf %oz{j} : {V8}")
            P(f"    %oex{j} = vector.expf<afn> %ong{j} : {V8}")
            P(f"    %odn{j} = vector.addf %oone, %oex{j} : {V8}")
            P(f"    %ogt{j} = vector.divf %osc{j}, %odn{j} : {V8}")
            P(f"    %ogb{j} = vector.fptrunc %ogt{j} : {V8} to vector<8xbf16>")
            ostores.append(f"      vector.store %ogb{j}, %out_view[%orow, %ogc{j}] : vector<8xbf16>, view<[%tokens]x{HV * DV}xbf16>")
    if "nostore" not in ABL:
        P("    scf.if %olive {")
        for l in ostores: P(l)
        P("    }")
    P(f"    scf.yield {', '.join([f'%sn{kb}' for kb in range(8)] + [n for n, _ in nxt])} : {rtypes}")
    P("  }")
    for kb in range(8):
        for e in range(8):
            P(f"  %so{kb}_{e}_a = index.add %soidx_l, {P.ci(16 * kb + 2 * e)} : index")
            P(f"  %so{kb}_{e} = index.assume %so{kb}_{e}_a [ge(%so{kb}_{e}_a, 0), lt(%so{kb}_{e}_a, %d_span)] : index")
            P(f"  %sov{kb}_{e} = vector.extract %fin{kb}[{e}] : {V8} -> f32")
            P(f"  view.store %sov{kb}_{e}, %d_view[%so{kb}_{e}] : f32, view<[%d_span]xf32>")
    P("  }")
    P("  kernel.return")
    P("}")
    return P


def render(P):
    for n in (0, 1, 2, 3, 4, 7, 8, 16, 31, 32, DK):
        P.consts.add(n)
    consts = "\n".join(f"  %k{n} = index.constant {n} : index" for n in sorted(P.consts))
    return "\n".join(P.out).replace("@@CONSTS@@", consts) + "\n"


if __name__ == "__main__":
    text = render(gen_prep()) + "\n" + render(gen_split())
    out = sys.argv[1] if len(sys.argv) > 1 else "gdn_split_gen.loom"
    open(out, "w").write(text)
    print(f"wrote {out}: {len(text.splitlines())} lines")
