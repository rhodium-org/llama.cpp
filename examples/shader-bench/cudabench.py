"""bench.py attn for CUDA (needs cupy): same data, same arms, same random draws, timed with the GPU's own clock.
usage: cudabench.py        D: folder of the captured data, default d; REPS: timed runs, default 40; WARM: ms of warm-up"""
import cupy as cp, numpy as np, os, time; L = [3, 10, 17, 24]; REPS = int(os.environ.get("REPS", 40)); WARM = float(os.environ.get("WARM", 300)); D = os.environ.get("D", "d"); H = 12
mod = cp.RawModule(code=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn.cu")).read()); K = {k: mod.get_function(k) for k in ("score", "score_g", "soft", "accum", "accum_g", "final_")}
print("device:", cp.cuda.runtime.getDeviceProperties(0)["name"].decode()); n = os.path.getsize(f"{D}/3.k") // (2 * 128 * 2); ch = -(-n // 64); u = np.uint32; print("cells", n)
raw = {l: {e: np.fromfile(f"{D}/{l}.{e}", np.float16).reshape(2, n, 128) for e in "kv"} | {"q": np.fromfile(f"{D}/{l}.q", np.float32).reshape(H, 128)} for l in L}
def ref(l):
    r = raw[l]; o = []
    for h in range(H): z = r["k"][h // 6].astype(np.float64) @ r["q"][h] / 128 ** .5; w = np.exp(z - z.max()); o.append(w @ r["v"][h // 6].astype(np.float64) / w.sum())
    return np.array(o)
B = {}
for l in L:
    k = np.pad(raw[l]["k"].reshape(2, n, 32, 4), ((0, 0), (0, -n % 16), (0, 0), (0, 0))).reshape(2, -1, 16, 32, 4).transpose(0, 1, 3, 2, 4)
    B[l] = dict(k=cp.asarray(k.copy()), v=cp.asarray(raw[l]["v"]), q=cp.asarray(raw[l]["q"]), s=cp.zeros(n * H, "f4"), i=cp.zeros(n * H, "u4"), w=cp.zeros(n * H, "f4"), n=cp.zeros(H, "u4"), t=cp.zeros(H, "f4"), a=cp.zeros(H * ch * 128, "f4"), o=cp.zeros((H, 128), "f4"))
def steps(g, mode, cut, cs=64):
    for l in L:
        b = B[l]; blk = lambda x, y, t: ((x, y), (t, 1))      # CuPy counts the grid in blocks
        yield "score", K["score_g" if g else "score"], *blk(ch, 2 if g else H, 64), (b["k"], b["q"], b["s"], u(n))
        yield "soft", K["soft"], *blk(H, 1, 256), (b["s"], b["i"], b["w"], b["n"], b["t"], u(n), u(mode), np.float32(cut), u(l))
        if g and mode == 0: yield "accum", K["accum_g"], *blk(-(-n // cs), 2, 32), (b["v"], b["w"], b["a"], u(n), u(cs))
        else: yield "accum", K["accum"], *blk(ch, H, 32), (b["v"], b["i"], b["w"], b["n"], b["a"], u(n), u(mode))
        yield "final", K["final_"], *blk(H, 1, 32), (b["a"], b["w"], b["n"], b["t"], b["o"], u(n), u(mode), u(cs))
st = cp.cuda.get_current_stream(); refs = {l: ref(l) for l in L}; med = lambda x: float(np.median(x))
def timed(fs):                                    # fs: (label, function) in order; total from first to last event, and each part
    ev = [cp.cuda.Event() for _ in range(len(fs) + 1)]; t0 = time.time(); tot = []; each = []
    while (time.time() - t0) * 1000 < WARM or not tot:
        for _, f in fs: f()
        st.synchronize(); tot = [0]
    tot = []
    for _ in range(REPS):
        ev[0].record()
        for (_, f), e in zip(fs, ev[1:]): f(); e.record()
        st.synchronize(); tot.append(cp.cuda.get_elapsed_time(ev[0], ev[-1])); each.append([cp.cuda.get_elapsed_time(a, b) for a, b in zip(ev, ev[1:])])
    by = {}
    for (name, _), t in zip(fs, np.median(each, 0)): by[name] = by.get(name, 0) + t
    return tot, by
arms = [("exact", 0, 0, 0), ("exact_g", 1, 0, 0), ("exact_g256", 1, 0, 0), ("exact_g1024", 1, 0, 0), ("drop_0.001", 0, 1, .001), ("sample_0.001", 0, 2, .001), ("sample_0.001_g", 1, 2, .001), ("sample_0.01_g", 1, 2, .01), ("sample_0.05_g", 1, 2, .05)]
def blas(l, o={}):                                # an independent exact answer from NVIDIA's own matrix library, on 32-bit floats
    b = B[l]; f = B[l].setdefault("f", [cp.asarray(raw[l][e].astype(np.float32)) for e in "kv"]); z = cp.matmul(b["q"].reshape(2, 6, 128), f[0].transpose(0, 2, 1)) / 128 ** .5
    w = cp.exp(z - z.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True); b["o"][...] = cp.matmul(w, f[1]).reshape(H, 128)
for rnd in range(2):
    for name, g, mode, cut in arms + [("blas_f32", None, 0, 0)]:
        fs = [("all", lambda l=l: blas(l)) for l in L] if g is None else [(s, lambda f=f, gr=gr, bl=bl, a=a: f((gr[0], gr[1]), (bl[0], bl[1]), a)) for s, f, gr, bl, a in steps(g, mode, cut, int(name[7:] or 64) if name.startswith("exact_g") else 64)]
        tot, by = timed(fs); e = [float(np.linalg.norm(B[l]["o"].get() - refs[l]) / np.linalg.norm(refs[l])) for l in L]; c = [1.0 if g is None else float(B[l]["n"].get().mean()) / n for l in L]
        print(f"{name:<28} median {med(tot):8.3f} ms  p10 {np.percentile(tot, 10):8.3f}  p90 {np.percentile(tot, 90):8.3f}  | " + " ".join(f"{k} {v:.3f}" for k, v in by.items()) + ("" if rnd else f"\n    error {' '.join(f'{x:.4f}' for x in e)}  values read {' '.join(f'{x:.1%}' for x in c)}"), flush=True)
