"""Wire the block-sparse kernel into MiniMax-H3 attention, at inference time.

The hook is ``transformer_options["optimized_attention_override"]``, read by
``wrap_attn`` in ``comfy/ldm/modules/attention.py``. H3 reaches it from its one
attention call site, ``comfy/ldm/minimax/model.py:172``.

The legacy ``set_model_attn1_patch`` hook does *not* work here: it is the
SD-UNet cross-attention path, and H3 is a DiT that never consults it. A patch
installed that way reports success and silently does nothing -- which is the
failure this whole module exists to avoid, hence the invocation counter below.

Layout at the call site: q/k/v arrive ``[1, 56, S, 128]`` bf16 with
``skip_reshape=True``, ``mask=None``, RoPE already applied. H3 does not pass
``skip_output_reshape``, so we owe it ``[1, S, 7168]`` back.
"""

from __future__ import annotations

import importlib
import logging

import torch

try:
    # Only present on ComfyUI builds with Comfy-Org/ComfyUI#16148 merged.
    # Its absence means the graph-break/VRAM-leak bug that fix addresses may
    # simply not exist yet on this install either -- the no-op fallback
    # below reproduces the pre-fix behaviour exactly, not a degraded one.
    from comfy.model_prefetch import pause_malloc_graph
except ImportError:
    import contextlib

    @contextlib.contextmanager
    def pause_malloc_graph(sync=False):
        yield

from .block_map import (
    get_block_map,
    get_protected_block_ranges,
    get_reference_quota_block_ranges,
    get_reference_quota_keep_count,
    mean_pool,
)
from .kernel import block_sparse_attention, warm_launch_config

log = logging.getLogger("H3Utils")

_H3_HEAD_DIM = 128
_OK_DTYPES = (torch.bfloat16, torch.float16)

# Dense-path backend candidates, tried in order. "pytorch" is a core
# ComfyUI name. "comfy_kitchen" is ComfyUI's own "Comfy Kitchen" int8 backend
# (--use-ck-attention), confirmed against comfy/ldm/modules/attention.py; the
# extra entries are kept as harmless fallbacks in case a future version
# renames it. "sage:*" modes are handled separately by _build_sage_dense_fn,
# below, since each one needs a specific pv_accum_dtype, not just a name
# lookup.
_BACKEND_CANDIDATES = {
    "pytorch": (("comfy.ldm.modules.attention", "attention_pytorch"),),
    "comfy_kitchen": (
        ("comfy.ldm.modules.attention", "attention_comfy_kitchen_int8"),
        ("comfy.ldm.modules.attention", "attention_ck"),
        ("comfy.ldm.modules.attention", "attention_composable_kernel"),
    ),
}

# Every mode a widely-used third-party SageAttention patch node offers, kept
# in the same order and named to match its dropdown so the two are
# recognizable side by side. Each maps to the exact sageattention kernel +
# pv_accum_dtype that node's own mode-to-kernel mapping uses -- pv_accum_dtype
# is not cosmetic,
# it is the single biggest speed/quality knob within sage (fp32 safest, fp16
# fastest and most prone to overflow-driven artifacts), so silently picking
# one for the user would defeat the point of exposing the modes at all.
_SAGE_KERNELS = {
    "qk_int8_pv_fp16_cuda": ("sageattn_qk_int8_pv_fp16_cuda", "fp32"),
    "qk_int8_pv_fp16_triton": ("sageattn_qk_int8_pv_fp16_triton", None),
    "qk_int8_pv_fp8_cuda": ("sageattn_qk_int8_pv_fp8_cuda", "fp32+fp32"),
    "qk_int8_pv_fp8_cuda++": ("sageattn_qk_int8_pv_fp8_cuda", "fp32+fp16"),
}
SAGE_MODES = ("sage:auto",) + tuple("sage:" + k for k in _SAGE_KERNELS)

_backend_cache = {}


def _build_sage_dense_fn(mode):
    """Build a dense-path callable for one ``sage:<kernel>`` mode.

    Calls the ``sageattention`` package directly -- the same package that
    third-party patch node wraps -- rather than depending on that node pack
    being installed, since its node isn't a stable importable API. The
    reshape / tensor_layout / mask handling below mirrors that node's own
    attention wrapper exactly, since that is what makes swapping this in a
    drop-in replacement for what that node does globally, just scoped to
    this model's dense steps.
    Returns None (with a logged reason) if ``sageattention`` isn't installed
    or the specific kernel this mode needs isn't in it.
    """
    kernel = mode.split(":", 1)[1] if ":" in mode else mode

    try:
        import sageattention as _sa
    except ImportError:
        log.warning(
            "[H3Utils] SLA: dense_backend=%r needs the 'sageattention' "
            "package (pip install sageattention), which is not importable "
            "here.", mode)
        return None

    if kernel == "auto":
        def call_sage(q, k, v, is_causal, attn_mask, tensor_layout):
            return _sa.sageattn(q, k, v, is_causal=is_causal,
                                attn_mask=attn_mask, tensor_layout=tensor_layout)
    else:
        spec = _SAGE_KERNELS.get(kernel)
        if spec is None:
            log.warning("[H3Utils] SLA: unrecognized sage mode %r.", mode)
            return None
        fn_name, pv_accum_dtype = spec
        fn = getattr(_sa, fn_name, None)
        if fn is None:
            log.warning(
                "[H3Utils] SLA: dense_backend=%r needs sageattention.%s, "
                "which this install's sageattention package does not have "
                "(older/newer version?).", mode, fn_name)
            return None
        if pv_accum_dtype is None:
            def call_sage(q, k, v, is_causal, attn_mask, tensor_layout, _fn=fn):
                return _fn(q, k, v, is_causal=is_causal, attn_mask=attn_mask,
                          tensor_layout=tensor_layout)
        else:
            def call_sage(q, k, v, is_causal, attn_mask, tensor_layout,
                         _fn=fn, _pv=pv_accum_dtype):
                return _fn(q, k, v, is_causal=is_causal, attn_mask=attn_mask,
                          pv_accum_dtype=_pv, tensor_layout=tensor_layout)

    def attention_sage_dense(q, k, v, heads, mask=None, attn_precision=None,
                             skip_reshape=False, skip_output_reshape=False,
                             **kwargs):
        # H3's call site always uses skip_reshape=True (see module docstring
        # above), but both branches are handled for robustness against any
        # other model this node might get wired to.
        if skip_reshape:
            b, _, _, dim_head = q.shape
            tensor_layout = "HND"
        else:
            b, _, dim_head = q.shape
            dim_head //= heads
            q, k, v = (t.view(b, -1, heads, dim_head) for t in (q, k, v))
            tensor_layout = "NHD"

        attn_mask = mask
        if attn_mask is not None:
            if attn_mask.ndim == 2:
                attn_mask = attn_mask.unsqueeze(0)
            if attn_mask.ndim == 3:
                attn_mask = attn_mask.unsqueeze(1)

        out = call_sage(q, k, v, False, attn_mask, tensor_layout)

        if tensor_layout == "HND":
            if not skip_output_reshape:
                out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
        else:
            if skip_output_reshape:
                out = out.transpose(1, 2)
            else:
                out = out.reshape(b, -1, heads * dim_head)
        return out

    attention_sage_dense.__name__ = "attention_" + mode.replace(":", "_").replace("+", "p")
    return attention_sage_dense


def _resolve_backend(name):
    """Look up a specific dense-path attention function by name.

    This deliberately does NOT go through ``optimized_attention`` /
    ``func`` -- that resolves whatever the launch flags or an attention
    override node currently have active (e.g. ``--use-ck-attention``), which
    is exactly what a pinned ``dense_backend`` needs to bypass. Returns None
    for \"auto\" (meaning: use whatever ``func`` is, the old behaviour) or when
    nothing matching was found on this ComfyUI install.
    """
    if name in (None, "auto"):
        return None
    if name in _backend_cache:
        return _backend_cache[name]

    if name in SAGE_MODES:
        fn = _build_sage_dense_fn(name)
        _backend_cache[name] = fn
        return fn

    fn = None
    for module_name, attr in _BACKEND_CANDIDATES.get(name, ()):
        try:
            module = importlib.import_module(module_name)
            fn = getattr(module, attr, None)
            if fn is not None:
                break
        except Exception:  # noqa: BLE001 - a bad candidate must not crash
            continue
    if fn is None:
        log.warning(
            "[H3Utils] SLA: could not resolve dense_backend=%r on this "
            "ComfyUI install; dense steps will use whatever backend the "
            "environment already has active instead.", name)
    _backend_cache[name] = fn
    return fn


def _parse_step_spec(spec):
    """Parse a user-facing step spec ("0,2,4-6") into a frozenset of 0-based
    step indices. Blank input returns an empty set. A bad token is skipped
    with a warning rather than raising -- a typo here must not kill the run.
    """
    steps = set()
    if not spec:
        return frozenset()
    for token in str(spec).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            if "-" in token[1:]:  # skip a leading '-' so "-1" isn't a range
                start_s, end_s = token.split("-", 1)
                start, end = int(start_s), int(end_s)
                steps.update(range(min(start, end), max(start, end) + 1))
            else:
                steps.add(int(token))
        except ValueError:
            log.warning("[H3Utils] SLA: ignoring unparsable dense_steps "
                        "token %r", token)
    return frozenset(steps)


def _new_state():
    return {
        "calls": 0,        # sparse invocations this run
        "dense": 0,        # fall-throughs this run
        "step": 0,         # logical sampler step, 1-based
        "n_steps": 0,
        "last_step_index": None,
        "summarized": False,
        "seq": 0,
        "kept": 0,
        "blocks": 0,
        "pinned": 0,
        "backend": None,   # what we displaced
        "dense_backend": None,  # what dense steps actually ran on
        "failed": None,    # first kernel failure, if any
        "fp16_saved": None,     # (fp16, bf16) matmul reduction flags to restore
        "call_idx": 0,       # this step's call count, for stabilize_motion
        "prev_lut": {},      # call_idx -> last sparse lut, for stabilize_motion
        "ck_reorder": None,  # cached (NK, LK, idx, sink_blocks) for the
                              # comfy_kitchen engine's protected-block reorder,
                              # when it's actually run-invariant (see
                              # _ck_sol_attn's `cacheable` check below).
        "pooled": {},        # (block, n, uuids) -> (kmean, vscale) f32 [H,D]
                              # buffers for the streaming path's previous-step
                              # statistics (native sol_attn_chunked pattern;
                              # allocated once under pause_malloc_graph,
                              # updated in place with copy_ afterwards).
        "light_bufs": {},    # (n, uuids) -> (qkv_q [n_q,3HD], qkv_r
                              # [r_max,3HD]) bf16: the streaming Light
                              # tier's persistent projection buffers
                              # (the #16148 pattern -- allocated once under
                              # pause_malloc_graph, then F.linear(out=)
                              # writes only; see _sla_light_bufs).
        "light_rank": {},    # (uuids, step) -> the Light tier's ranked
                              # reference spans for that step (computed by
                              # the step's first eligible block, reused by
                              # the other 49 -- see
                              # _sla_light_reference_blocks).
        "plans": {},         # (spans, n, device) -> cached producer row-order
                              # plan for the streaming path (bounded LRU; the
                              # spans are layout-driven, so plans are safe to
                              # keep across runs).
        "freqs_plan": None,  # (weakref(rope_freqs), plan, reordered freqs)
                              # one-time cache for the streaming path's
                              # rope-frequency reorder (the native's own
                              # plan_rope_freqs trick).
    }


def _reset_run_state(state):
    """Reset per-sampling-run counters while preserving the displaced backend."""
    state["calls"] = 0
    state["dense"] = 0
    state["step"] = 0
    state["n_steps"] = 0
    state["last_step_index"] = None
    state["summarized"] = False
    state["seq"] = 0
    state["kept"] = 0
    state["blocks"] = 0
    state["pinned"] = 0
    state["failed"] = None
    # Catches the case the end-of-run clear (in the wrapper) can't: a
    # generation that got cancelled mid-run never reaches that clear, so
    # stabilize_motion's held tensors from the abandoned run would otherwise
    # sit in VRAM until this next-run detection fires here.
    state["prev_lut"].clear()
    state["ck_reorder"] = None


def _summarise(state, sparsity, blkq, blkk):
    """One line per sampling run. Never one per block -- there are 50 of those."""
    if state["calls"] == 0:
        log.warning(
            "[H3Utils] SLA: patch installed but never invoked -- attention was "
            "NOT sparsified. (%d dense fall-throughs; check that the model going "
            "into the sampler is the one this node returned.)", state["dense"],
        )
        return
    real = 1.0 - (state["kept"] / state["blocks"]) if state["blocks"] else 0.0
    log.info(
        "[H3Utils] SLA: %d calls | S=%d | blocks %d/%d kept (%.1f%% sparse, "
        "asked %.0f%%) | %d pinned | BLK=%dx%d | %d dense fall-throughs "
        "(on %s) | displaced %s",
        state["calls"], state["seq"], state["kept"], state["blocks"], real * 100.0,
        sparsity * 100.0, state["pinned"], blkq, blkk, state["dense"],
        state["dense_backend"] or "?", state["backend"] or "?",
    )
    if state["failed"] is not None:
        log.warning("[H3Utils] SLA: kernel fell back to dense at least once: %s",
                    state["failed"])


_CK_WARNED: set = set()
_CK_BLOCK = 64   # comfy_kitchen's sol_attn hardcodes this key-block size


def _ck_warn_once(key, message):
    if key not in _CK_WARNED:
        _CK_WARNED.add(key)
        log.warning("[H3Utils] comfy_kitchen engine: %s", message)


_CK_ACCEPTED_DTYPES = None

def _ck_accepted_dtypes():
    """The dtypes the installed sol_attn kernel accepts for q/k/v, cached.

    bfloat16 is the one every wheel in this pack's documented range
    accepts; current kernels take fp16 too (the installed 0.2.42 CUDA
    constraint on q/k/v is exactly that pair). Rather than hard-coding what
    we think the installed version accepts, we ask the installed package's
    OWN constraint registry -- the same table its dispatcher uses to
    validate calls -- so "accepted" here is a sufficient condition for the
    call not to be rejected. If the registry is unavailable (a future
    layout, a stub install), we stay on the conservative bf16-only default,
    which only ever costs an extra cast, never a failed call.
    """
    global _CK_ACCEPTED_DTYPES
    if _CK_ACCEPTED_DTYPES is None:
        accepted = {torch.bfloat16}
        try:
            from comfy_kitchen.registry import registry
            c = registry.get_constraints("cuda", "sol_attn")
            if c is not None:
                q = c.params.get("q")
                if q is not None and getattr(q, "dtypes", None):
                    accepted = set(q.dtypes) | {torch.bfloat16}
        except Exception:
            pass
        _CK_ACCEPTED_DTYPES = accepted
    return _CK_ACCEPTED_DTYPES


_CK_SOL_PARAMS = None

def _ck_sol_attn_params():
    """The installed sol_attn's parameter names, cached.

    Feature-detects NEWER arguments (token_aug and future additions) so an
    older wheel gets a one-time warning instead of a TypeError that would
    fall the whole run back to dense. Empty when comfy_kitchen itself is
    absent (the caller's own import guard handles that path).
    """
    global _CK_SOL_PARAMS
    if _CK_SOL_PARAMS is None:
        try:
            import inspect

            import comfy_kitchen as ck
            _CK_SOL_PARAMS = frozenset(
                inspect.signature(ck.sol_attn).parameters)
        except Exception:
            _CK_SOL_PARAMS = frozenset()
    return _CK_SOL_PARAMS


def _ck_rank_blocks_globally(qb, kb, first, last, qk_scale):
    """Rank key blocks [first, last) by a query-AVERAGED pooled score.

    This is the same smoothed-mean-pool-then-dot scoring block_map.py's own
    get_block_map uses for routing, except averaged over every query block
    into one representative query vector first. That averaging is the whole
    point: comfy_kitchen's ``sink_blocks`` is one set for the entire call,
    not per query block, so a per-query ranking (what the Triton engine's
    own reference quota actually does -- see get_block_map's docstring) has
    nowhere to go here. This is used only for the Light reference-protection
    tier; Heavy Enforcement needs no ranking at all since every block in the
    range qualifies regardless of score.

    Returns block indices in [first, last), best score first.

    Callers may pass views: the streaming Light tier feeds this the qkv
    projection's channel slices (``qkv.view(N, 3, H, D)[:, c]``), which are
    strided and never contiguous, while ``mean_pool``'s Triton kernel
    indexes flat. Make any non-contiguous input contiguous first -- a no-op
    for the model-level path, whose transposed tensors already are.
    """
    if not qb.is_contiguous():
        qb = qb.contiguous()
    if not kb.is_contiguous():
        kb = kb.contiguous()
    pooled_q = mean_pool(qb, _CK_BLOCK).mean(dim=2, keepdim=True)   # (B,H,1,D)
    mu = kb.mean(dim=1, dtype=torch.float32)
    pooled_k = mean_pool(kb, _CK_BLOCK) - mu[:, :, None, :]         # (B,H,NK,D)
    scores = (pooled_q @ pooled_k.transpose(-1, -2)) * qk_scale     # (B,H,1,NK)
    scores = scores.mean(dim=(0, 1, 2))                             # (NK,) global
    order = torch.argsort(scores[first:last], descending=True)
    return (order + first).tolist()


def _ck_protected_block_set(qb, kb, NK, prefix, protected_ranges,
                            reference_ranges, reference_sparsity, qk_scale):
    """Every key-block index that must be exact for this call, combining
    prefix/audio protection AND reference protection into ONE set -- see
    ``_ck_sol_attn``'s docstring for how this set becomes a single
    contiguous ``sink_blocks`` range. Returns a sorted list, or ``None`` if
    nothing needs protecting.
    """
    protected = set()
    for first, last in get_protected_block_ranges(
        prefix, protected_ranges, _CK_BLOCK, NK
    ):
        protected.update(range(first, last))

    if reference_sparsity is not None:
        for first, last in get_reference_quota_block_ranges(
            reference_ranges, prefix, protected_ranges, _CK_BLOCK, NK
        ):
            block_count = last - first
            keep = get_reference_quota_keep_count(block_count, reference_sparsity)
            if keep <= 0:
                continue
            if keep >= block_count:
                # Heavy Enforcement: every block in the range qualifies for
                # every query already, so folding it into one global sink
                # set is exact, not an approximation of anything.
                protected.update(range(first, last))
            else:
                # Light: the Triton engine picks this PER query block (see
                # get_block_map's docstring). sink_blocks is necessarily one
                # set for the whole call, so this ranks blocks by a
                # query-averaged score instead of a per-query one -- a real
                # approximation, disclosed via the warning in _ck_sol_attn,
                # not silently treated as equivalent.
                top = _ck_rank_blocks_globally(qb, kb, first, last, qk_scale)
                protected.update(top[:keep])

    return sorted(protected) if protected else None


def _ck_sol_attn(qb, kb, vb, topk_ratio, prefix, protected_ranges,
                 reference_ranges, reference_sparsity, stabilize_motion,
                 qk_scale, tail_correction=True, token_aug=0, ref_bias=0.0,
                 state=None, spark=False, tau=0.0):
    """Route through comfy_kitchen's real compiled sol_attn kernel (see
    Comfy-Org/ComfyUI PR #16072, comfy_kitchen>=0.2.32) instead of this
    package's own Triton path -- real CUDA int8 compute and a built-in
    pooled tail term (gated by ``tail_correction`` the same as the Triton
    path, rather than always on).

    ``sink_blocks`` only expresses ONE contiguous always-exact range, but
    attention's output does not depend on the order of keys/values -- only
    on which ones are attended and their values, since summing over the key
    axis is order-invariant. So prefix protection, every span in
    ``protected_ranges``, and reference protection are combined into one
    key-block SET (``_ck_protected_block_set``), K and V are reordered
    (same permutation applied to both) so that whole set is contiguous at
    the front, and ``sink_blocks=[0, len(set))`` covers exactly that -- exact
    for prefix/protect_ranges/Heavy Enforcement (all query-independent
    already), an approximation only for the Light reference tier specifically
    (see ``_ck_protected_block_set``'s docstring for why). No un-permutation
    of the output is needed: query rows are never touched, only key/value
    order, and attention is invariant to that.

    ``state``, when given, caches the reorder ``idx``/``sink_blocks`` across
    calls within one run. Whenever the protected set is NOT the Light
    reference tier, it depends only on the fixed H3 payload layout
    (``prefix``/``protected_ranges``/Heavy Enforcement's ranges are all
    content-independent) -- so it is identical on every one of the ~50-something
    layers and every step of the same generation, yet was previously being
    rebuilt from scratch (a Python set, a list comprehension over up to
    ~NK blocks, a fresh ``torch.arange``/``torch.cat``) on every single one
    of those calls. Cached here instead, invalidated whenever ``NK``/``LK``
    change (a resolution change reusing the same patched clone) or by the
    caller's own per-run reset. The Light tier is deliberately excluded from
    the cache: its ranking depends on this call's actual Q/K content
    (``_ck_rank_blocks_globally``), so it must be recomputed every call
    regardless -- caching it would silently freeze the "best-scoring 20%"
    of the reference range to whatever the first call happened to pick.

    This does not reduce the K/V reorder itself -- ``kb``/``vb`` differ by
    layer, so the actual ``index_select`` copy still runs every call. That
    cost is structural: ``sol_attn`` only accepts one contiguous sink range,
    so protecting a non-contiguous token set requires physically reordering
    K/V into one first. Fixing that would mean a ``sol_attn`` that accepts
    an arbitrary index list instead of a single range -- a comfy_kitchen
    change, not something this file's Python glue can route around.

    ``stabilize_motion`` has no equivalent here regardless: sol_attn's
    routing is stateless per call, with no analogue to this file's cross-step
    LUT stickiness. Silently ignored with a one-time warning, same "never
    cost the user their run" policy as the rest of this file.

    ``token_aug`` (0, or a multiple of 64 up to 256) is passed straight
    through to sol_attn when nonzero: up to that many INDIVIDUAL tokens per
    query block -- the highest-scoring ones outside the routed key blocks --
    are attended exactly on top of the routed set. It is a newer sol_attn
    argument, so it is feature-detected via ``_ck_sol_attn_params`` (one-time
    warning on wheels that predate it) and a no-op at 0, keeping the default
    call bit-identical to the pre-change behaviour.

    ``ref_bias`` (>= 0, in natural-log units) is a per-key attention boost
    for the REFERENCE blocks inside the sink: the kernel's ``key_bias`` adds
    it to the exact-branch logits of those keys only, multiplying their
    attention weight by e^alpha relative to the other exact keys -- a weight
    floor independent of their raw QK scores. Protection (Heavy/Light) makes
    references computed exactly; this makes them WEIGHTED, which matters
    most in the early steps, when video queries score reference tokens weakly
    and the routed video blocks drown them out. It cannot disturb routing
    (topk selection runs on raw scores, the bias touches the final exact
    branch only), costs nothing at 0, and is a no-op when the sink holds no
    reference blocks (reference_protection Off, or the Light quota dropped
    them). Prefix/audio-only sinks keep a zero bias. The argument is
    feature-detected like token_aug, and ignored by the triton engine.

    ``tau`` (>= 0; 0 = strict topk, the default) is the native-compatibility
    retention dial: forwarded to the ck kernel's ``tau`` argument (the
    comfy_kitchen and spark engines; the triton path ignores it), it makes
    every query block also keep its tau-gated heavy tail of near-max-score
    blocks on top of the topk floor -- the core's own native sparse node
    runs this at 1.3, which is why it tracks dense output tighter per row
    than a strict topk path. Higher tau keeps more mass (closer to dense, a
    bit slower); 0 restores the classic 1.6.10 strict-topk selection. It is
    a quality dial, not a correctness one: the exact/protected set is
    untouched. Feature-detected like token_aug, with the same one-time
    warning fallback on older wheels.

    ``spark`` (the node's third engine value, needs
    comfy-kitchen>=0.2.43) passes ``key_order_from`` -- the Spark-Attn key
    grouping (arXiv 2611.24256): rows below that point keep their place,
    and every head's rows from it on are regrouped so each 64-token block
    holds similar keys (the kernel's Spark-Reblock: features are the unit
    keys under the queries' covariance in their top principal subspace,
    recursively split along each node's principal directions), so topk's
    per-block selection routes more accurately than against fixed raster
    blocks; with the key order active the kernel's pooled tail becomes one
    summary per QUERY ROW (Spark-Reweight, the kernel's tail mode 2)
    instead of one per query block. ``key_order_from`` counts the reordered
    sequence, so the protected sink (if any) sits at the front and the
    grouping starts at ``len(protected_blocks) * 64`` -- with everything
    protected there is nothing left to group, and the argument is left off.
    The kernel's key order cannot be combined with ``token_aug``,
    ``key_bias``, ``q_offset``, ``block_len`` or ``coarse_gate``, so
    ``token_aug`` and ``ref_bias`` are ignored under spark with one-time
    warnings each; on a wheel predating the argument the call runs without
    the regrouping instead of failing (one-time warning, plain
    comfy_kitchen semantics).
    """
    import comfy_kitchen as ck   # ImportError -> caller's except -> dense()

    if stabilize_motion:
        _ck_warn_once(
            "stabilize_motion",
            "stabilize_motion has no equivalent in the comfy_kitchen engine "
            "(routing is stateless per call) and is ignored here.")

    B, LK, H, D = kb.shape
    NK = (LK + _CK_BLOCK - 1) // _CK_BLOCK

    # Only cacheable when nothing about the reorder depends on this call's
    # actual content. reference_sparsity in (None, 0.0) covers Off and Heavy
    # Enforcement respectively -- both purely layout-driven. Anything else
    # (the Light tier) ranks blocks by score every call and must not be
    # reused across layers.
    cacheable = (
        state is not None
        and (reference_sparsity is None or reference_sparsity <= 0.0)
    )
    cached = state.get("ck_reorder") if cacheable else None

    if cached is not None and cached[0] == NK and cached[1] == LK:
        idx, sink_blocks = cached[2], cached[3]
        # The protected block list rides along too (entry element 4): the
        # ref_bias mapping below needs to know WHICH original blocks the
        # sink holds, and on a cache hit it is not computed this call.
        protected_blocks = cached[4]
    else:
        protected_blocks = None
        if protected_ranges is not None or prefix > 0 or reference_sparsity is not None:
            if reference_sparsity is not None and 0.0 < reference_sparsity < 1.0:
                _ck_warn_once(
                    "reference_light",
                    "reference_protection's Light tier is approximated here by "
                    "a query-averaged global ranking, not the Triton engine's "
                    "true per-query-block selection -- see "
                    "_ck_protected_block_set's docstring. Heavy Enforcement has "
                    "no such gap.")
            protected_blocks = _ck_protected_block_set(
                qb, kb, NK, prefix, protected_ranges, reference_ranges,
                reference_sparsity, qk_scale,
            )

        if protected_blocks:
            if protected_blocks == list(range(len(protected_blocks))):
                # The protected set is already the leading contiguous run
                # [0, M): the sink range can point at the front of the
                # sequence directly, and the "reorder that puts it first" is
                # the identity permutation. Skip the two full-sequence
                # index_select copies (each a large fraction of a gigabyte
                # of bandwidth at 768p/15s) that the general case below
                # pays on every sparse call -- protect_audio's language
                # ranges with no audio in the payload are exactly this
                # shape, so this is the everyday configuration.
                idx = None
            else:
                protected_set = set(protected_blocks)
                rest = [b for b in range(NK) if b not in protected_set]
                # Guarded the same way prev_lut's one-time allocation is
                # guarded below: this only runs once per run (cache miss),
                # but "once" is exactly what trips up a captured/replayed
                # graph if it isn't told to ignore this allocation -- see
                # this file's own prev_lut comment for the full reasoning.
                with pause_malloc_graph():
                    idx = torch.cat([
                        torch.arange(b * _CK_BLOCK, min(LK, (b + 1) * _CK_BLOCK), device=kb.device)
                        for b in (protected_blocks + rest)
                    ])
            sink_blocks = [0, len(protected_blocks)]
        else:
            idx = None
            sink_blocks = [0, 0]

        if cacheable:
            state["ck_reorder"] = (NK, LK, idx, sink_blocks, protected_blocks)

    if idx is not None:
        kb, vb = kb.index_select(1, idx), vb.index_select(1, idx)

    # The current kernel takes the model's own dtype: 0.2.42's CUDA
    # constraint on q/k/v is exactly {bf16, fp16}, so the common case (a
    # bf16 or fp16 H3 run) pays ZERO cast copies at all. Older wheels in
    # this pack's documented range may be bf16-only, so ask the installed
    # package's own constraint registry which dtypes its sol_attn accepts
    # and cast only for dtypes it doesn't (see _ck_accepted_dtypes). The
    # cast that does happen (an fp32 attention path, say) is cast back on
    # the way out so the caller sees the dtype it handed us.
    cast = qb.dtype not in _ck_accepted_dtypes()
    qc, kc, vc = (
        (t.to(torch.bfloat16) if cast else t) for t in (qb, kb, vb)
    )

    # The spark engine's key order (key_order_from, needs
    # comfy-kitchen>=0.2.43) is the kernel's Spark-Attn grouping: rows
    # below the protected sink keep their place, every other row is
    # regrouped per head into similar-key 64-blocks, and the pooled tail
    # runs per query row. It cannot share the call with token_aug or
    # key_bias, so those are warned-and-dropped there instead of thrown.
    order_supported = "key_order_from" in _ck_sol_attn_params()
    if spark and not order_supported:
        _ck_warn_once(
            "spark_wheel",
            "the spark engine needs comfy-kitchen>=0.2.43 (sol_attn's "
            "key_order_from / Spark-Attn support); this wheel predates it, "
            "so the call runs without the key regrouping (plain "
            "comfy_kitchen semantics).")
        spark = False

    extra = {}
    if spark:
        if token_aug:
            _ck_warn_once(
                "spark_token_aug",
                "token_aug cannot be combined with the spark engine's key "
                "grouping (key_order_from) and is ignored in that engine.")
        if ref_bias > 0:
            _ck_warn_once(
                "spark_ref_bias",
                "ref_bias (key_bias) cannot be combined with the spark "
                "engine's key grouping (key_order_from) and is ignored in "
                "that engine.")
        # The protected set (if any) sits at the front as the sink and
        # keeps its original rows below key_order_from; Spark-Reblock
        # groups every row after it. Nothing protected -> the whole
        # sequence groups. Everything protected -> nothing left to group.
        start = (len(protected_blocks) * _CK_BLOCK) if protected_blocks else 0
        if start < LK:
            extra["key_order_from"] = start
    else:
        # token_aug (0 or a multiple of 64 up to 256): up to this many
        # individual tokens per query block -- the highest-scoring ones
        # outside the routed blocks -- attended exactly. A newer sol_attn
        # argument, so it is feature-detected rather than pinned: older
        # wheels log a one-time warning and run without it instead of a
        # TypeError falling the run to dense.
        if token_aug:
            if "token_aug" in _ck_sol_attn_params():
                extra["token_aug"] = int(token_aug)
            else:
                _ck_warn_once(
                    "token_aug",
                    "token_aug needs a newer comfy_kitchen whose sol_attn exposes "
                    "that argument; it is ignored here (the installed kernel "
                    "predates it).")

        # ref_bias: a natural-log weight floor on the reference keys, attached
        # per FINAL position -- position p holds original block
        # protected_blocks[p] (true in the reorder case by construction, and in
        # the identity-skip case because the protected set IS [0, M)). Only
        # blocks that START inside a reference range get the boost; prefix and
        # audio sinks stay zero (protected, but not references).
        if ref_bias > 0:
            if "key_bias" in _ck_sol_attn_params():
                bias = torch.zeros(LK, device=qb.device, dtype=torch.float32)
                for pos, b in enumerate(protected_blocks or ()):
                    if any(
                        rs <= b * _CK_BLOCK < re
                        for rs, re in (reference_ranges or ())
                    ):
                        bias[pos * _CK_BLOCK:min(LK, (pos + 1) * _CK_BLOCK)] = (
                            float(ref_bias))
                if bias.any():
                    extra["key_bias"] = bias
            else:
                _ck_warn_once(
                    "ref_bias",
                    "ref_bias needs a newer comfy_kitchen whose sol_attn accepts "
                    "key_bias; it is ignored here (the installed kernel predates "
                    "it).")

    # tau (native-compatibility retention): 0 keeps the classic strict topk
    # selection; >0 also keeps each query block's tau-gated heavy tail of
    # near-max-score blocks, the core's native node behaviour (it runs 1.3).
    if tau > 0:
        if "tau" in _ck_sol_attn_params():
            extra["tau"] = tau
        else:
            _ck_warn_once(
                "tau",
                "tau needs a comfy_kitchen whose sol_attn accepts it; it is "
                "ignored here (strict topk selection, the classic 1.6.10 "
                "behaviour).")

    out = ck.sol_attn(
        qc, kc, vc, scale=qk_scale, sink_blocks=sink_blocks, sink_q=[0, 0],
        topk_ratio=topk_ratio, tail=bool(tail_correction), **extra
    )
    return out.to(qb.dtype) if cast else out


# ============================================================================
# Streaming (block-level) sparse path for the comfy_kitchen and spark
# engines.
#
# The long-video crash (2026-12-10, step-0 free-path abort under the dynamic
# VRAM loader's staging storm) traced to this path's model-level footprint:
# the model materializes full q/k/v (~1.6 GB at 2MP/24s) plus this pack's
# per-layer machinery, while the core's own H3 sparse node streams qkv in
# 4K-token producer slices straight into the kernel (full Q/K/V never
# built, ~1 GB of short-lived churn) and survives the same render. This
# section ports the comfy_kitchen/spark engines onto that architecture --
# the core's h3_sparse_attention + make_h3_block_patch as the template --
# with this pack's feature set on top:
#
#   * the protected set (prefix + protect_audio spans + reference
#     protection, the model-level path's exact spans) is expressed as the
#     PRODUCER'S ROW ORDER: protected rows are projected first, so the
#     kernel's single contiguous sink_blocks range covers them with no
#     materialized k/v reorder copy (the 1 GB pair the model-level path
#     paid per layer when the set was multi-span);
#   * spark's key_order_from points at the first row after that protected
#     sink, exactly as the model-level path computes it;
#   * the previous step's kmean/vscale ride along per conditioning branch
#     (the kernel's own streaming statistics: the first call for a branch
#     measures, every later call reuses);
#   * rope and the q/k rms-norms run INSIDE the kernel (it takes
#     rope_freqs + the norm weights), so the block hands it raw qkv
#     projections only;
#   * the output is restored to the original row order IN PLACE (a rotation
#     per non-leading protected span, a few-K-row clone each -- not a
#     whole-output temp) before the block's own out_proj.
#
# triton stays on the model-level path (its pooled selection needs the full
# key statistics and has no kernel-side equivalent); dense steps, short
# sequences, batch>1, non-H3 models, and old-wheel fallbacks all route
# through the model-level override's dense gate exactly as before, because
# the block patch declines a block precisely when that gate would (both
# read the same transformer_options the wrapper sets).
# ============================================================================

_SLA_PRODUCER_CHUNK = 4096
_SLA_PLAN_CACHE = 4
_SLA_CHUNKED_PARAMS = None
_SLA_CHUNKED_ORDER = None


def _sla_chunked_params():
    """The installed sol_attn_chunked's parameter set, probed once -- the
    same feature-detection pattern as _ck_sol_attn_params, against the
    CHUNKED kernel (its argument set is what this section passes)."""
    global _SLA_CHUNKED_PARAMS
    if _SLA_CHUNKED_PARAMS is None:
        try:
            import inspect
            import comfy_kitchen as ck
            _SLA_CHUNKED_PARAMS = (
                set(inspect.signature(ck.sol_attn_chunked).parameters)
                if hasattr(ck, "sol_attn_chunked") else set()
            )
        except Exception:                          # noqa: BLE001
            _SLA_CHUNKED_PARAMS = set()
    return _SLA_CHUNKED_PARAMS


def _sla_chunked_supports_order():
    """key_order_from on the chunked kernel (the spark engine's grouping)
    needs the 0.2.43 ordering family there too, not just on sol_attn."""
    global _SLA_CHUNKED_ORDER
    if _SLA_CHUNKED_ORDER is None:
        _SLA_CHUNKED_ORDER = "key_order_from" in _sla_chunked_params()
    return _SLA_CHUNKED_ORDER


def _comfy_cast_weight(weight, device):
    """``comfy.model_management.cast_to`` with a pass-through fallback.
    Under the dynamic VRAM loader the norm weights may sit in a staged
    state (the vbar arena's own bookkeeping); ``cast_to`` is the core's
    own bridge for exactly that -- the native h3_sparse_attention passes
    its q/k norm weights to the kernel through the same call."""
    try:
        import comfy.model_management as mm
        return mm.cast_to(weight, device=device)
    except Exception:                          # noqa: BLE001
        return weight


class _StepData:
    """Per-step SLA state, published as one stable object.

    The model compiler (torch.compile plus the Comfy allocator "malloc
    graph", Comfy-Org/ComfyUI #16148) captures the diffusion model's
    forward. ``transformer_options`` is a shared dict that flows into
    that captured region: the model itself fills it (layout, sigmas,
    uuids) and the core's native sparse node only ever reads stable keys
    from it. Publishing SLA's per-step values as new keys with fresh
    values in that dict once per step made the captured region re-validate
    against a dict whose contents changed on every replay -- what the
    compiler diagnostic reports as graph breaks / rogues (measured 12/8
    on a 104k-token run for this node vs 0/0 for the native node, whose
    iterations were ~8 s/it faster). So the per-step data now lives here:
    the wrapper writes one small object per step (``spatch.step_data``),
    the block/model paths read it as a stable attribute, and this node
    never writes the shared dict.
    """

    __slots__ = ("dense", "prefix", "protected_ranges", "reference_ranges",
                 "stabilize_query_from")

    def __init__(self, dense=False, prefix=0, protected_ranges=(),
                 reference_ranges=(), stabilize_query_from=0):
        self.dense = bool(dense)
        self.prefix = int(prefix)
        self.protected_ranges = tuple(protected_ranges)
        self.reference_ranges = tuple(reference_ranges)
        self.stabilize_query_from = int(stabilize_query_from)


def _sla_step_data(spatch, to):
    """This step's SLA data: the stable object the wrapper publishes.

    The legacy fallback reads the old ``transformer_options`` keys, only
    when no step object exists (direct callers that bypass the wrapper,
    e.g. unit tests) -- read-only, never written.
    """
    sd = getattr(spatch, "step_data", None)
    if sd is not None:
        return sd
    return _StepData(
        dense=bool(to.get("_h3sla_dense", False)),
        prefix=int(to.get("_h3sla_prefix", 0) or 0),
        protected_ranges=to.get("_h3sla_protected_ranges") or (),
        reference_ranges=to.get("_h3sla_reference_ranges") or (),
        stabilize_query_from=int(to.get("_h3sla_stabilize_query_from", 0) or 0),
    )


class _SLAPatch:
    """The streaming path's per-model configuration + shared run state.

    ``state`` is the SAME dict the model-level override and the per-step
    wrapper close over (one run's counters, one set of warnings, the
    pooled statistics and row plans) -- the block patch, the override and
    the wrapper must all agree, and sharing the dict is what makes their
    dense/sparse boundaries coincide by construction.

    ``step_data`` (see ``_StepData``) is the one per-step value this
    object carries: the wrapper publishes a fresh instance once per step
    instead of writing new keys into the shared ``transformer_options``
    dict, keeping the compiler's captured region stable across replays.
    """

    def __init__(self, state, engine, sparsity_ratio, min_seq_len,
                 protect_audio, reference_sparsity, tail_correction,
                 token_aug, ref_bias, stabilize_motion, full_prefix=False,
                 tau=0.0):
        self.state = state
        self.engine = engine
        self.sparsity_ratio = sparsity_ratio
        self.min_seq_len = min_seq_len
        self.protect_audio = protect_audio
        self.reference_sparsity = reference_sparsity
        self.tail_correction = tail_correction
        self.token_aug = token_aug
        self.ref_bias = ref_bias
        self.stabilize_motion = stabilize_motion
        # "Full Prefix" tier (the v1.7.0+ quality behavior that used to be
        # implicit in Off): pin EVERY row before the first video segment
        # (text + refs + audio) exactly. Default False restores the v1.6.10
        # Off/Light/Heavy semantics -- protect_audio's language + audio
        # spans (+ the reference quota tier) are the only pinned rows, the
        # leading region is NOT, so references run sparse and the asked
        # sparsity ratio is reachable (a 12-ref layout pinned ~494 of 1628
        # blocks under the old default, clamping an asked 80% to ~50%).
        self.full_prefix = bool(full_prefix)
        # Native-compatibility retention dial, forwarded to the kernel's
        # tau argument (both ck engines; the triton path's per-query LUT
        # has no tau analogue and ignores it). 0 = strict topk selection
        # (the classic 1.6.10 behaviour, the default); the core's own
        # native node runs 1.3, where every query block also keeps the
        # tau-gated heavy tail of near-max-score blocks on top of the topk
        # floor -- more retained mass, closer to dense per row, a bit
        # slower. It is a quality dial, not a correctness one.
        self.tau = max(0.0, float(tau))
        self.step_data = None
        self._warned = set()

    def warn_once(self, key, message):
        if key not in self._warned:
            self._warned.add(key)
            log.warning("[H3Utils] SLA: %s", message)


def _sla_stream_eligible(spatch, to, h, head_dim):
    """May this block run the streaming kernel? Returns a reason string,
    None when eligible. Every check mirrors the model-level override's
    dense gate on the same inputs, so a block this declines is dense-
    eligible there (and vice versa) -- the two paths can never disagree on
    who runs sparse.

    The extra checks beyond the model-level gate are the chunked kernel's
    own constraints: B=1 (its producer form), the H3 head width, and the
    compiled kernel's availability on this device. A batch>1 H3 render
    (exotic; the pipeline is B=1) declines here and the model-level
    override takes the call on the full q/k/v path, exactly as pre-port.
    """
    if _sla_step_data(spatch, to).dense:
        return "dense step"
    if 1.0 - spatch.sparsity_ratio >= 1.0:
        return "sparsity 0.0 (dense by definition)"
    # The H3 block input is 2D [n, hidden]: the model is batch-1 internally
    # (its residual stream carries no batch dimension -- the native core
    # path indexes its token slices the same way). Any other shape is not
    # the H3 block contract and declines here for the model-level path.
    if h.dim() != 2:
        return "h dim %d (the H3 block input is [S, hidden]; the model-level path takes the call)" % h.dim()
    S = h.shape[0]
    if h.dtype not in _OK_DTYPES:
        return "dtype %s (kernel takes bf16/fp16)" % h.dtype
    if head_dim != _H3_HEAD_DIM:
        return "head_dim %d (H3 is %d)" % (head_dim, _H3_HEAD_DIM)
    if S < spatch.min_seq_len:
        return "S=%d < min_seq_len=%d" % (S, spatch.min_seq_len)
    if not _sla_chunked_params():
        return "no compiled sol_attn_chunked kernel (comfy_kitchen missing?)"
    try:
        import comfy_kitchen as ck
        if not ck.sol_attn_is_available(h.device, head_dim):
            return "no sol_attn kernel for head_dim %d on this device" % head_dim
    except Exception:                          # noqa: BLE001
        return "sol_attn availability check failed"
    return None


def _sla_merge_spans(spans):
    """Sort and merge the protected token spans into disjoint, non-adjacent
    (start, stop) pairs. Returns [] when nothing is protected."""
    if not spans:
        return []
    out = []
    for a, b in sorted(spans):
        if not out or a > out[-1][1]:
            out.append([a, b])
        else:
            out[-1][1] = max(out[-1][1], b)
    return [(a, b) for a, b in out if b > a]


def _sla_light_bufs(spatch, key, n_q, r_rows, heads, dim, device):
    """The streaming Light tier's projection buffers, allocated ONCE per
    branch under the malloc-graph pause (the #16148 long-lived pattern, the
    same as the pooled kmean/vscale stats). Every step then writes into them
    in place with F.linear(out=...) -- a fixed-address write is what a
    captured malloc-graph replay needs, so the tier adds NO new allocation
    pattern after the first step. (The per-block allocation storm this
    replaces -- a ~176 MiB qkv projection plus ranker scratch on every one
    of the 50 block calls of a step -- is exactly what made the aimdo graph
    fail to compile its allocation set and raise 'aimdo memory compile
    error' mid-run, breaking the dense hand-off behind it: 2026-12-11
    server crash, reproducible only on the Light tier because it is the
    only tier that ranks at all.)"""
    bufs = spatch.state["light_bufs"].get(key)
    if bufs is None or bufs[1].shape[0] < r_rows:
        with pause_malloc_graph():
            bufs = (
                torch.empty((n_q, 3 * heads * dim), dtype=torch.bfloat16,
                            device=device),
                torch.empty((max(r_rows, 1), 3 * heads * dim),
                            dtype=torch.bfloat16, device=device),
            )
            spatch.state["light_bufs"][key] = bufs
    return bufs


def _sla_light_reference_blocks(spatch, attn, h, reference_ranges, device,
                                prefix=0, protected_ranges=(), step=None,
                                branch_key=None):
    """The Light reference tier for the streaming path: the best-scoring
    ``reference_sparsity`` fraction of each reference range, as token
    spans. The model-level tier ranks with the normed/rotated full q/k;
    this path never materializes those, so the disclosed approximation
    runs the SAME query-averaged pooled ranker (_ck_rank_blocks_globally)
    on the raw qkv projections of the reference rows (a bounded slice each)
    with the query population as the first producer chunk's rows -- the
    exact prefix queries, which are the rows that anchor references. One
    time warning says so plainly.

    RANKING FREQUENCY: the inputs that can change the ranking are this
    step's hidden state and the layout. Both are constant across the 50
    block calls of a step, so the ranking is computed ONCE per step (by
    the first eligible block) and cached for the rest -- the same
    first-call-per-branch approximation class the kernel's own kmean/vscale
    streaming statistics ride on, at a cost of 49 redundant qkv
    projections per step saved. (Ranking per block instead would re-pay
    the projection and ranker scratch on every call.)

    The quota runs only over blocks NOT already guaranteed: the exact
    ``get_reference_quota_block_ranges`` subtraction the model-level tier
    uses (``prefix`` + protect_audio's spans subtracted, the "never pays
    for a block that is already guaranteed" rule). A reference range that
    sits entirely under the leading prefix -- the everyday H3 layout at
    ANY ref size, since the prefix is the video start -- therefore ranks
    nothing and costs nothing: the ranked spans would merge into the
    prefix regardless. Only ranges that extend past the protected set (a
    reference video packed after the target video, a prefix-less call) pay
    the per-step ranking, over their uncovered part only.
    """
    rows_count = h.shape[0]
    qk_scale = attn.head_dim ** -0.5
    q_g = None
    spans = []
    # the per-step ranking cache: one entry per (branch, step), the stale
    # step's entry evicted on write (a few KB at most, two entries live)
    lr = None
    lkey = None
    if step is not None and branch_key is not None:
        lr = spatch.state["light_rank"]
        lkey = (branch_key, step)
        if lkey in lr:
            return lr[lkey]
    n_q = min(_SLA_PRODUCER_CHUNK, rows_count)
    for first, last in get_reference_quota_block_ranges(
            reference_ranges, prefix, protected_ranges, _CK_BLOCK,
            (rows_count + _CK_BLOCK - 1) // _CK_BLOCK):
        block_count = last - first
        keep = get_reference_quota_keep_count(block_count, spatch.reference_sparsity)
        if keep <= 0:
            continue
        # First range that actually ranks: the one-time disclosure.
        spatch.warn_once(
            "streaming_light",
            "reference_protection's Light tier runs on the streaming "
            "engine's query-averaged ranking over the RAW qkv "
            "projections (query population: the first producer chunk's "
            "rows), not the model-level path's normed full-q/k ranking "
            "-- a coarser approximation of the same 'best % of every "
            "reference range' guarantee. The ranking is computed once per "
            "step (first eligible block) and reused across the step's "
            "blocks -- the same first-call-per-branch approximation the "
            "kernel's kmean/vscale statistics use.")
        r0, r1 = first * _CK_BLOCK, min(rows_count, last * _CK_BLOCK)
        rlen = r1 - r0
        if q_g is None:
            # the persistent-buffer projections (allocated once per branch,
            # written in place every step -- see _sla_light_bufs): the
            # ~176 MiB qkv projection and its ranker scratch no longer
            # appear as new allocation patterns on the streaming path.
            qkv_q, qkv_r = _sla_light_bufs(
                spatch, branch_key, n_q, rlen, attn.heads, attn.head_dim,
                device)
            q_rows = torch.arange(n_q, device=device)
            torch.nn.functional.linear(h[q_rows], attn.qkv_proj.weight,
                                       out=qkv_q)
            q_g = qkv_q.view(n_q, 3, attn.heads, attn.head_dim)[:, 0].unsqueeze(0)
        r_view = qkv_r[:rlen]
        torch.nn.functional.linear(h[r0:r1], attn.qkv_proj.weight,
                                   out=r_view)
        k_g = r_view.view(rlen, 3, attn.heads, attn.head_dim)[:, 1].unsqueeze(0)
        order = _ck_rank_blocks_globally(q_g, k_g, 0, block_count, qk_scale)
        for b in order[:keep]:
            spans.append((r0 + b * _CK_BLOCK, r0 + min(rlen, (b + 1) * _CK_BLOCK)))
    if lkey is not None and lr is not None:
        for k in [k for k in lr if k[0] == branch_key and k[1] != step]:
            del lr[k]
        lr[lkey] = spans
    return spans


def _sla_protected_spans(spatch, to, n, attn, h):
    """The protected token spans in original order -- the model-level path's
    protected block SET, in token units: protect_audio's language/audio
    spans, the reference protection (Heavy folded in exactly; Light ranked
    per call; Off contributes nothing), and -- under the ``full_prefix``
    tier only -- the exact leading prefix up to the first video segment.
    Content-independent except for the Light tier (its ranking depends on
    this call's content and is never plan-cached, the model-level path's
    ``cacheable`` rule made explicit).

    Tier semantics (v1.7.3, restored from the v1.6.10 behavior this
    pack's user base was trained on): Off/Light/Heavy protect language +
    audio and the reference tier, and leave the leading region (text +
    refs + audio under the video start) in the SPARSE region -- references
    participate in topk selection and the asked sparsity ratio is
    reachable. The v1.7.0+ "pin everything before the video" quality
    behavior is now the explicit ``full_prefix`` tier: it pins the whole
    leading region (refs included), so the asked ratio only applies to
    the video region (visible in the run summary's ``pinned`` count).
    """
    sd = _sla_step_data(spatch, to)
    spans = []
    prefix = sd.prefix if (spatch.full_prefix and 0 < sd.prefix <= n) else 0
    if prefix:
        # prefix == n (the whole sequence is the exact prefix -- a
        # short-of-video layout) protects everything: the model-level
        # path's "everything pinned" case, kept exact here as well.
        spans.append((0, min(prefix, n)))
    if spatch.protect_audio:
        spans.extend((a, b) for a, b in sd.protected_ranges)
    if not spans and spatch.protect_audio and 0 < sd.prefix <= n:
        # Legacy payload (the wrapper emitted no spans): v1.6.10 pinned the
        # leading region as the only protection available (its read was
        # gated on protect_audio, matched here).
        spans.append((0, min(sd.prefix, n)))
    if spatch.reference_sparsity is not None:
        ref_ranges = sd.reference_ranges
        if ref_ranges:
            if spatch.reference_sparsity <= 0.0:
                # Heavy Enforcement: every block in the ranges qualifies for
                # every query -- exact, layout-driven, plan-cacheable.
                spans.extend((int(a), int(b)) for a, b in ref_ranges)
            else:
                # The quota subtracts what is already guaranteed (the model-
                # level tier's exact rule): under full_prefix the prefix
                # covers the everyday leading reference region, so Light
                # ranks -- and pays the per-step projection for -- only
                # references that extend past the protected set. Without
                # the prefix (the v1.6.10 Off/Light/Heavy tiers) the ref
                # ranges are uncovered by the protected set and rank fully.
                # The ranking itself is computed once per step and cached
                # for the step's other blocks (see the function's docstring);
                # its buffers are the persistent light_bufs pair.
                spans.extend(_sla_light_reference_blocks(
                    spatch, attn, h, ref_ranges, h.device,
                    prefix=prefix,
                    protected_ranges=(
                        sd.protected_ranges
                        if spatch.protect_audio else ()),
                    step=spatch.state["step"],
                    branch_key=tuple(to.get("uuids", ()))))
    return _sla_merge_spans(spans)


def _sla_row_plan(spatch, spans, n, device):
    """The cached producer row order for a protected span set, plus its
    in-place restore description. Key: (spans, n, device) -- layout-driven,
    identical across every layer and step of the same generation, so it is
    built ONCE (under the malloc-graph pause, the #16148 pattern: a tensor
    that becomes long-lived by being stored must not look like a rogue
    allocation to the compiler's graph) and reused after; the cache is
    bounded like the core's own plan cache.

    The row order puts the protected spans (original relative order) at the
    front and every other row after them in original relative order -- the
    kernel's sink_blocks=[0, M) then covers the whole set, and the output's
    rows come back in that order. ``restore`` holds, per span, its position
    in the kernel's row order; _sla_restore_rows undoes the pull-to-front
    with one contiguous rotation per non-leading span. The everyday
    configuration -- the protected set already the leading contiguous run
    (the model-level path's identity-skip case) -- is the identity and
    restores for free."""
    state = spatch.state
    key = (tuple(spans), n, str(device))
    cached = state["plans"].get(key)
    if cached is not None:
        return cached
    if spans:
        src = [i for s, e in spans for i in range(s, e)]
        used = set(src)
        src.extend(i for i in range(n) if i not in used)
    else:
        src = None
    with pause_malloc_graph():
        if src is None:
            inv_t = None
            rows = [slice(0, n)]
        else:
            inv = [0] * n
            for new_pos, old in enumerate(src):
                inv[old] = new_pos
            src_t = torch.tensor(src, dtype=torch.int32, device=device)
            inv_t = torch.tensor(inv, dtype=torch.int32, device=device)
            # Producer chunks: 4096-aligned boundaries in the EMISSION
            # stream (which is what the kernel's 64-aligned-starts rule
            # counts); a chunk whose rows are contiguous in the original
            # space is a plain slice (no index copy), a gather otherwise --
            # the core's own plan["rows"] technique verbatim.
            rows = []
            for c0 in range(0, n, _SLA_PRODUCER_CHUNK):
                c = src_t[c0:c0 + _SLA_PRODUCER_CHUNK]
                if c.numel() and bool((c.diff() == 1).all()):
                    rows.append(slice(int(c[0]), int(c[-1]) + 1))
                else:
                    rows.append(c)
        span_starts = [0]
        for s, e in spans:
            span_starts.append(span_starts[-1] + (e - s))
        plan = {
            "spans": tuple(spans),
            "src_is_identity": src is None,
            "n": n,
            "inv": inv_t,
            "rows": rows,
            "span_starts": tuple(span_starts),
            "n_prot_blocks": (
                (sum(e - s for s, e in spans) + _CK_BLOCK - 1) // _CK_BLOCK
                if spans else 0
            ),
        }
    while len(state["plans"]) >= _SLA_PLAN_CACHE:
        state["plans"].pop(next(iter(state["plans"])))
    state["plans"][key] = plan
    return plan


def _sla_restore_rows(out, plan):
    """Undo the producer's row order IN PLACE. The row order is the
    protected spans (original relative order) followed by the complement
    (original relative order); its inverse is a sequence of contiguous-
    block rotations -- one per non-leading span, applied from the LAST to
    the first so each rotation sees a clean region -- and each rotation
    clones only the span's own rows (a few K rows at most) rather than a
    whole-output temp. Rows after the last protected span never move at
    all. The identity plan (no protected rows, or the protected set already
    leading) is a no-op."""
    if plan["src_is_identity"]:
        return
    starts = plan["span_starts"]
    for k in range(len(plan["spans"]) - 1, -1, -1):
        s, e = plan["spans"][k]
        p = starts[k]
        a = e - s
        if s == p:
            continue                       # already leading (or first span)
        # Region [p, s+a) currently holds [the span's rows | the rows the
        # span pushed out of [p, s)); the target is [those rows | the
        # span]. The rotation goes through a region-sized clone (the span
        # plus the rows between the previous protected span and this one --
        # a few K rows in practice, a short-lived temp freed at the end of
        # the call): torch's copy_ rejects overlapping views outright, so
        # an in-region in-place shift is off the table, and the clone keeps
        # every copy trivially non-overlapping.
        region = out[p:s + a]
        tmp = region.clone()
        region[:s - p].copy_(tmp[a:])
        region[s - p:].copy_(tmp[:a])


def _sla_plan_rope_freqs(spatch, rope_freqs, plan):
    """The kernel rotates rows in the emission order, so the frequencies
    must arrive rotated the same way. A [1, n, ...] float gather -- small
    by an order of magnitude against anything this section avoids --
    rebuilt only when the live rope_freqs tensor or the plan changes
    (same weakref-cache trick as the core's own plan_rope_freqs; a new
    tensor every step means a rebuild per step, which is the native's own
    cost for this line)."""
    if plan["src_is_identity"]:
        return rope_freqs
    import weakref
    n = rope_freqs.shape[1]
    hit = spatch.state["freqs_plan"]
    if hit is not None and hit[0]() is rope_freqs and hit[1] is plan:
        return hit[2]
    padded = rope_freqs.new_zeros((1, n) + tuple(rope_freqs.shape[2:]))
    padded[0, plan["inv"]] = rope_freqs[0]
    spatch.state["freqs_plan"] = (weakref.ref(rope_freqs), plan, padded)
    return padded


def _sla_pooled_stats(spatch, key, heads, device):
    """This branch's previous-step (kmean, vscale) buffers -- the kernel's
    own streaming statistics: the FIRST call for a key passes kmean=None
    and the producer runs twice (measure, then quantize, the one-time cost
    the native documents); every later call rides on the previous step's
    numbers. Allocated once under the malloc-graph pause (they outlive the
    step -- exactly the long-lived-stored case the #16148 pattern exists
    for), updated in place with copy_ on every call (a fixed-address write
    is what a captured graph replay needs, so it needs no pausing)."""
    state = spatch.state
    pooled = state["pooled"].get(key)
    first = pooled is None
    if first:
        with pause_malloc_graph():
            pooled = (
                torch.empty((heads, _H3_HEAD_DIM), dtype=torch.float32,
                            device=device),
                torch.empty((heads, _H3_HEAD_DIM), dtype=torch.float32,
                            device=device),
            )
            state["pooled"][key] = pooled
    return pooled, first


def h3_sla_sparse_attention(attn, h, rope_freqs, to, spatch, block_index):
    """One H3 block's attention through the streaming sparse kernel -- the
    drop-in contract of the block's own attention function (raw block input
    in, out_proj'd original-row-order result out). Returns None when the
    call must run dense instead; the caller's dense hand-off then reaches
    the model-level override, whose gate agreed by construction.

    The wrapper's per-step data arrives as ``spatch.step_data`` (see
    ``_StepData``) -- the protected spans, the prefix, the reference
    ranges and the dense-step flag, published once per step as one stable
    object -- the same value the model-level override reads, which is how
    the two paths stay in agreement about who runs sparse.

    The ENTIRE attempt -- protected-span construction (the Light tier's
    content-dependent ranking included), the row plan, the kernel call,
    and the output restore -- runs under the model-level path's failure
    contract: any exception is remembered once (``state["failed"]``) and
    this call is handed to the dense path instead. A plan bug must never
    kill the run, and the kernel's own errors already couldn't.
    """

    if _sla_stream_eligible(spatch, to, h, attn.head_dim) is not None:
        return None

    S = h.shape[0]                      # 2D [S, hidden] (eligibility-checked)
    H, D = attn.heads, attn.head_dim
    device = h.device
    topk_ratio = 1.0 - spatch.sparsity_ratio

    if spatch.ref_bias > 0:
        spatch.warn_once(
            "streaming_ref_bias",
            "ref_bias (key_bias) is not a sol_attn_chunked parameter and is "
            "ignored on the streaming path; calls short of min_seq_len still "
            "run the model-level comfy_kitchen path with ref_bias applied.")
    if spatch.stabilize_motion:
        spatch.warn_once(
            "stabilize_motion",
            "stabilize_motion has no equivalent in the comfy_kitchen engine "
            "(routing is stateless per call) and is ignored here.")

    try:
        import comfy_kitchen as ck   # ImportError -> the dense hand-off below

        # --- the protected set, in original token order. The Light tier's
        # ranking depends on this call's actual q/k (never plan-cached), so
        # it runs inside the contract: a failure here degrades this call to
        # dense exactly like a kernel failure, instead of escaping through
        # the model's forward.
        spans = _sla_protected_spans(spatch, to, S, attn, h)
        plan = _sla_row_plan(spatch, spans, S, device)
        n_prot_blocks = plan["n_prot_blocks"]

        # --- the branch's streaming statistics (previous step's kmean/vscale)
        key = (block_index, S, tuple(to.get("uuids", ())))
        pooled, first = _sla_pooled_stats(spatch, key, H, device)

        # --- engine-specific call extras
        extra = {}
        if spatch.engine == "spark":
            if not _sla_chunked_supports_order():
                spatch.warn_once(
                    "spark_wheel",
                    "the spark engine needs comfy-kitchen>=0.2.43's "
                    "key_order_from on the chunked kernel; this wheel "
                    "predates it, so the call runs without the key "
                    "regrouping (plain comfy_kitchen semantics).")
            else:
                if spatch.token_aug:
                    spatch.warn_once(
                        "spark_token_aug",
                        "token_aug cannot be combined with the spark "
                        "engine's key grouping (key_order_from) and is "
                        "ignored in that engine.")
                if spatch.ref_bias > 0:
                    spatch.warn_once(
                        "spark_ref_bias",
                        "ref_bias (key_bias) cannot be combined with the "
                        "spark engine's key grouping (key_order_from) and "
                        "is ignored in that engine.")
                # The protected set (if any) sits at the front as the sink
                # and keeps its rows below key_order_from; Spark-Reblock
                # groups every row after it. Nothing protected -> the whole
                # sequence groups (start 0). Everything protected ->
                # nothing left to group, and the argument is left off.
                start = n_prot_blocks * _CK_BLOCK
                if start < S:
                    extra["key_order_from"] = start
        elif spatch.token_aug:
            if "token_aug" in _sla_chunked_params():
                extra["token_aug"] = int(spatch.token_aug)
            else:
                spatch.warn_once(
                    "token_aug",
                    "token_aug needs a newer comfy_kitchen whose "
                    "sol_attn_chunked exposes that argument; it is ignored "
                    "here (the installed kernel predates it).")

        # --- tau (native-compatibility retention, both ck engines): 0 keeps
        # the classic strict topk selection; >0 also keeps each query
        # block's tau-gated heavy tail of near-max-score blocks, the core's
        # native node behaviour (it runs 1.3).
        if spatch.tau > 0:
            if "tau" in _sla_chunked_params():
                extra["tau"] = spatch.tau
            else:
                spatch.warn_once(
                    "tau",
                    "tau needs a comfy_kitchen whose sol_attn_chunked "
                    "accepts it; it is ignored here (strict topk selection, "
                    "the classic 1.6.10 behaviour).")

        # --- the producer: 4096-token qkv projections in the plan's row order
        def chunks():
            for r in plan["rows"]:
                yield attn.qkv_proj(h[r])

        def run():
            return ck.sol_attn_chunked(
                chunks, t=S, h=H,
                rope_freqs=_sla_plan_rope_freqs(spatch, rope_freqs, plan),
                qk_norm_weights=(
                    _comfy_cast_weight(attn.q_norm.weight, device),
                    _comfy_cast_weight(attn.k_norm.weight, device)),
                kmean=None if first else pooled[0],
                vscale=None if first else pooled[1],
                scale=D ** -0.5,
                topk_ratio=topk_ratio,
                sink_blocks=[0, n_prot_blocks] if n_prot_blocks else [0, 0],
                sink_q=[0, 0],
                rope_eps=attn.q_norm.eps,
                tail=bool(spatch.tail_correction),
                **extra,
            )

        out, kmean_next, vscale_next = run()
        pooled[0].copy_(kmean_next)
        pooled[1].copy_(vscale_next)

        out = out.view(S, H * D)
        _sla_restore_rows(out, plan)

        st = spatch.state
        st["calls"] += 1
        st["seq"] = S
        # Nominal bookkeeping for the run summary: the kernel routes its own
        # per-query-block topk internally (topk_ratio of the 64-block grid),
        # so the counted figure is the nominal kept fraction plus the
        # always-exact protected blocks -- the same quantity the
        # model-level path reports.
        n_blocks = (S + _CK_BLOCK - 1) // _CK_BLOCK
        st["kept"] = max(st["kept"], int(topk_ratio * n_blocks) + n_prot_blocks)
        st["blocks"] = max(st["blocks"], n_blocks)
        st["pinned"] = n_prot_blocks

        return attn.out_proj(out)
    except Exception as exc:                     # noqa: BLE001
        # A failed sparse attempt must never kill the run -- and "attempt"
        # means the whole thing, not just the kernel call: a failure in the
        # plan construction (the Light-tier ranking, the row plan, the rope
        # reorder, the restore rotation) degrades exactly like a kernel
        # failure. Remember the first failure for the run summary (the
        # model-level path's exact policy) and hand this call to dense.
        if spatch.state["failed"] is None:
            spatch.state["failed"] = "%s: %s" % (exc.__class__.__name__, exc)
            log.warning(
                "[H3Utils] SLA: streaming path failed (engine=%s, block=%d), "
                "falling back to dense for the rest of this run: %s",
                spatch.engine, block_index, spatch.state["failed"],
                exc_info=True,
            )
        return None


def make_h3_sla_block_patch(block, block_index, spatch):
    """The block-level swap (the core's make_h3_block_patch, verbatim in
    shape): the block runs with its attention function replaced by the
    streaming path when eligible; otherwise it runs exactly as the model
    would (the model-level override's dense gate then finishes the job, on
    the dense_backend pin). A mid-call decline (the gate passed at block
    entry but not at the attention call -- a dtype edge in practice) or a
    failed sparse attempt hands the call to the block's OWN attention
    function -- the unpatched behaviour, which reaches the model-level
    override's gate the same way."""
    attn = block.attn

    def attention(h, rope_freqs=None, transformer_options={}):
        out = h3_sla_sparse_attention(attn, h, rope_freqs, transformer_options,
                                      spatch, block_index)
        if out is not None:
            return out
        # Dense hand-off: the block's own attention function (its q/k/v
        # projection, norm, rope and the override's gate), not the streaming
        # path again.
        return _h3_sla_block_dense(attn, h, rope_freqs, transformer_options)

    def block_patch(args, extra):
        to = args.get("transformer_options") or {}
        reason = _sla_stream_eligible(spatch, to, args["img"], attn.head_dim)
        if reason is None:
            args = {**args, "attention": attention}
        else:
            spatch.warn_once(
                ("dense", block_index, reason),
                "streaming path dense for block %d: %s (the model-level "
                "dense gate runs the call)" % (block_index, reason))
        return extra["original_block"](args)

    return block_patch


def _h3_sla_block_dense(attn_fn, h, rope_freqs, transformer_options):
    """The mid-call dense hand-off: run the block's own attention function
    (its normal q/k/v projection, norm, rope and the model-level
    override's gate), so a failed sparse attempt degrades exactly to what
    the unpatched block would have run -- never a hard error. (Re-entering
    the whole original block instead is not possible from here: the block's
    wrapper also needs the t_emb/mod_segments this call site does not
    carry, and a missing-arg KeyError there used to surface as a
    misleading "handle missing" failure.)"""
    return attn_fn(h, rope_freqs=rope_freqs,
                   transformer_options=transformer_options)


def _make_override(state, sparsity_ratio, blkq, blkk, min_seq_len,
                   protect_audio=True, dense_fn=None, stabilize_motion=False,
                   reference_sparsity=None, tail_correction=False,
                   use_int8_qk=False, use_int8_pv=False, engine="triton",
                   token_aug=0, ref_bias=0.0, spatch=None):
    """``dense_fn``, when not None, is a specific backend (e.g. always
    ``attention_pytorch``) that every dense fall-through uses instead of
    ``func``. Without it, ``func`` is whatever ``optimized_attention``
    currently resolves to -- which can be ck-attention under
    ``--use-ck-attention`` or an attention-override node, and running the
    dense steps on ck measurably loses quality versus pytorch. Pinning
    ``dense_fn`` makes the dense path deterministic regardless of what else
    is set globally; the sparse path is unaffected either way, since it
    never calls ``func`` at all.

    ``stabilize_motion`` carries each layer's near-cutoff target-video choices
    into ``get_block_map`` as a tie-breaker (see block_map.py). Text and audio
    query routing remains step-local. ``state["call_idx"]``
    is the layer identity this relies on -- it counts calls within the
    current step, reset to 0 by the wrapper at the top of every step, and it
    works because the model graph is static: the Nth attention call happens
    in the same layer every step.

    ``engine="comfy_kitchen"`` swaps this file's own Triton kernel for
    comfy_kitchen's real compiled sol_attn kernel -- see ``_ck_sol_attn``'s
    docstring for exactly what that engine cannot express relative to
    ``engine="triton"`` (the default, and everything documented above).

    ``engine="spark"`` runs that same compiled kernel with Spark-Attn key
    grouping (needs comfy-kitchen>=0.2.43): the protected set is still
    ordered to the front as the sink, and ``key_order_from`` then points at
    the first row after it, so the kernel's Spark-Reblock regroups every
    remaining row of each head into 64-token blocks of similar keys and the
    pooled tail runs per query row (arXiv 2611.24256). ``token_aug`` and
    ``ref_bias`` are inexpressible alongside the key order and are ignored
    in that engine with one-time warnings -- see ``_ck_sol_attn``.

    ``token_aug`` (0, or a multiple of 64 up to 256) is forwarded to the
    comfy_kitchen engine's sol_attn call only (see ``_ck_sol_attn``); the
    triton engine has no equivalent and ignores it.

    ``ref_bias`` (>= 0) is the same story: forwarded to the comfy_kitchen
    engine only (see ``_ck_sol_attn`` for the exact semantics); the triton
    engine ignores it.
    """
    topk_ratio = 1.0 - sparsity_ratio

    def override(func, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        def dense():
            state["dense"] += 1
            call = dense_fn or func
            if state["dense_backend"] is None:
                state["dense_backend"] = getattr(call, "__name__", repr(call))
            return call(q, k, v, heads, mask=mask, attn_precision=attn_precision,
                        skip_reshape=skip_reshape,
                        skip_output_reshape=skip_output_reshape, **kwargs)

        if state["backend"] is None:
            state["backend"] = getattr(func, "__name__", repr(func))

        to = kwargs.get("transformer_options") or {}
        sd = _sla_step_data(spatch, to)

        # Anything that is not the packed H3 self-attention goes straight
        # through. The min_seq_len guard is what keeps the 2-block token refiner
        # (S = text length, a few hundred) and lower-resolution runs on dense
        # attention, where block sparsity would cost more than it saves.
        if (
            not skip_reshape
            or mask is not None
            or q.ndim != 4
            or q.shape[-1] != _H3_HEAD_DIM
            or q.dtype not in _OK_DTYPES
            or q.shape[2] < min_seq_len
            or sd.dense
        ):
            return dense()

        # sparsity 0.0 ("disable sparsity without removing the node") is a
        # dense call by definition: every kernel in this pack routes a
        # strict FRACTION of the key blocks, and sol_attn's constraint
        # system rejects topk_ratio == 1.0 outright. Route it straight to
        # dense instead of paying a kernel call that can only be rejected
        # (and would set state["failed"] with a confusing log line).
        if topk_ratio >= 1.0:
            return dense()

        try:
            B, H, S, D = q.shape

            # [1, H, S, D] -> [1, S, H, D]. H3 builds q/k/v as [S, H, D] and
            # transposes for the call, so this transposes back onto the original
            # memory: contiguous already, and the copy is a no-op. A BHSD kernel
            # would instead cost a real ~1.3 GB copy per tensor at 768p/15s.
            qb, kb, vb = (t.transpose(1, 2) for t in (q, k, v))
            if not qb.is_contiguous():
                qb, kb, vb = qb.contiguous(), kb.contiguous(), vb.contiguous()

            # Audio/language protection is deliberately all-or-nothing: testing
            # found partial audio quotas unstable for negligible speed benefit.
            # Visual references retain their independent sparse quota.
            # Tier semantics (v1.7.3): Off/Light/Heavy restore v1.6.10 --
            # language + audio (+ the reference tier) are the only protected
            # rows, the leading region stays in the sparse region and the
            # asked sparsity ratio is reachable. "Full Prefix" (the v1.7.0+
            # quality behavior that used to be implicit in Off) additionally
            # pins everything before the first video segment (refs included).
            protected_ranges = None
            prefix = 0
            full_prefix = spatch is not None and spatch.full_prefix
            if protect_audio:
                protected_ranges = list(sd.protected_ranges) or None
                if protected_ranges is None or full_prefix:
                    prefix = int(sd.prefix) or 0
            if prefix >= S:
                prefix = 0
            stabilize_query_from = sd.stabilize_query_from
            reference_ranges = list(sd.reference_ranges) or None

            call_idx = state["call_idx"]
            state["call_idx"] = call_idx + 1
            prev_lut = state["prev_lut"].get(call_idx) if stabilize_motion else None

            qk_scale = D ** -0.5

            use_ck = engine in ("comfy_kitchen", "spark")

            if use_ck:
                out = _ck_sol_attn(qb, kb, vb, topk_ratio, prefix,
                                   protected_ranges, reference_ranges,
                                   reference_sparsity, stabilize_motion,
                                   qk_scale, tail_correction=tail_correction,
                                   token_aug=token_aug, ref_bias=ref_bias,
                                   state=state, spark=(engine == "spark"),
                                   tau=spatch.tau if spatch is not None
                                   else 0.0)
                # comfy_kitchen's sol_attn hardcodes a 64-token block; these
                # are for the same run-summary stats the Triton path below
                # reports, not a real selection this file made.
                blocks = (S + 64 - 1) // 64
                topk = max(0, min(blocks - 1, max(1, round(topk_ratio * blocks))))
            else:
                if stabilize_motion:
                    lut, topk, history, *rest = get_block_map(
                        qb, kb, topk_ratio, blkq, blkk,
                        protect_upto=prefix, prev_lut=prev_lut,
                        protect_ranges=protected_ranges, return_history=True,
                        stabilize_query_from=stabilize_query_from,
                        reference_ranges=reference_ranges,
                        reference_sparsity=reference_sparsity,
                        v=vb, qk_scale=qk_scale, tail_correction=tail_correction,
                    )
                    # Only the bounded boundary slice is retained -- see
                    # block_map.py. Storing the full lut here is what made this
                    # grow to several GB per run at 768p with stabilize_motion on.
                    #
                    # This dict entry is exactly the pattern Comfy-Org/ComfyUI
                    # #16148 fixed for their own VSA plan/pooled-stats caches:
                    # a fresh tensor becoming long-lived by being stored for
                    # the NEXT step's use, which the comfy compiler's malloc
                    # graph treats as a rogue allocation and severs -- at a
                    # real VRAM cost, every layer, every step. Mirroring
                    # their fix exactly, not just pausing around it: allocate
                    # the persistent buffer ONCE (paused), then update its
                    # values in place with copy_() on every later call
                    # (unpaused -- writing into an already-allocated fixed
                    # address is exactly what graph replay needs, so it does
                    # not need pausing). The shape check re-allocates if this
                    # layer's history shape ever changes (a resolution or
                    # sparsity change between runs reusing the same cached
                    # model patch) rather than crashing on a mismatched
                    # copy_(). This is a no-op fallback to the old
                    # pause-every-call behaviour on older ComfyUI or with the
                    # compiler disabled -- see the import guard above.
                    cached = state["prev_lut"].get(call_idx)
                    if cached is None or cached.shape != history.shape:
                        with pause_malloc_graph():
                            cached = torch.empty_like(history)
                            state["prev_lut"][call_idx] = cached
                    cached.copy_(history)
                    tail = rest[0] if tail_correction else None
                else:
                    lut, topk, *rest = get_block_map(
                        qb, kb, topk_ratio, blkq, blkk,
                        protect_upto=prefix, prev_lut=prev_lut,
                        protect_ranges=protected_ranges,
                        reference_ranges=reference_ranges,
                        reference_sparsity=reference_sparsity,
                        v=vb, qk_scale=qk_scale, tail_correction=tail_correction,
                    )
                    tail = rest[0] if tail_correction else None
                out = block_sparse_attention(qb, kb, vb, lut, topk, blkq, blkk,
                                             qk_scale=qk_scale, tail=tail,
                                             use_int8_qk=use_int8_qk,
                                             use_int8_pv=use_int8_pv)
                blocks = (S + blkk - 1) // blkk

            state["calls"] += 1
            state["seq"] = S
            state["kept"] = topk
            state["blocks"] = blocks
            # Same computation for both engines now that _ck_sol_attn
            # actually protects multi-span protect_ranges too (see its
            # docstring) -- just at comfy_kitchen's fixed 64-token block
            # size for the ck branch instead of this run's blkk.
            pinned_block_size = _CK_BLOCK if use_ck else blkk
            state["pinned"] = sum(
                last - first for first, last in get_protected_block_ranges(
                    prefix, protected_ranges, pinned_block_size, state["blocks"]
                )
            )

            # [1, S, H, D] -> what the caller expects
            if skip_output_reshape:
                return out.transpose(1, 2)
            return out.reshape(B, S, H * D)

        except Exception as exc:  # noqa: BLE001 - a bad kernel must not kill the run
            if state["failed"] is None:
                state["failed"] = "%s: %s" % (exc.__class__.__name__, exc)
                # Visible on purpose, for every engine now, not just
                # comfy_kitchen: every real mystery so far in this file's
                # history turned out to be exactly this failing silently and
                # falling to dense, which at typical sparsity is not far
                # enough from sparse speed to be obviously wrong from timing
                # alone. A debug-level log nobody sees is worse than no log.
                log.warning(
                    "[H3Utils] SLA kernel failed (engine=%s), falling back "
                    "to dense for the rest of this run: %s",
                    engine, state["failed"], exc_info=True,
                )
            return dense()

    return override


def _call_next_wrapper(executor, *args, **kwargs):
    """Advance the ComfyUI wrapper chain instead of jumping to the base model.

    Current ComfyUI ``WrapperExecutor`` instances are callable; calling them
    advances to the next registered wrapper. Calling ``executor.original`` here
    would bypass every wrapper installed after SLA (for example Spectrum's H3
    instrumentation), which makes those patches silently lose the native model
    call. The type fallback only preserves the tiny executor shims used by this
    package's historical unit tests and older compatibility harnesses.
    """
    if not isinstance(executor, type) and callable(executor):
        return executor(*args, **kwargs)
    return executor.original(*args, **kwargs)


def _sequence_scalar(value):
    """Return the first scalar from a Python sequence, or None when unavailable."""
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return float(value[0])
    return None


def _tagged_text_ranges(start, stop, text_token_tags, wanted_tag, fallback):
    """Return contiguous spans for one H3 presentation-token tag."""
    if text_token_tags is None:
        return fallback
    try:
        if hasattr(text_token_tags, "reshape"):
            tags = text_token_tags.reshape(-1).tolist()
        else:
            tags = list(text_token_tags)
    except (AttributeError, TypeError, ValueError):
        return fallback

    expected = int(stop) - int(start)
    if len(tags) != expected:
        return fallback
    try:
        tags = [int(tag) for tag in tags]
    except (TypeError, ValueError):
        return fallback

    ranges = []
    run_start = None
    for offset, tag in enumerate(tags):
        is_wanted = tag == wanted_tag
        if is_wanted and run_start is None:
            run_start = offset
        elif not is_wanted and run_start is not None:
            ranges.append((int(start) + run_start, int(start) + offset))
            run_start = None
    if run_start is not None:
        ranges.append((int(start) + run_start, int(stop)))
    return tuple(ranges)


def _language_token_ranges(start, stop, text_token_tags):
    """Return language spans, safely falling back to the whole text segment."""
    return _tagged_text_ranges(
        start, stop, text_token_tags, 1, ((int(start), int(stop)),)
    )


def _vision_token_ranges(start, stop, text_token_tags):
    """Return Qwen vision spans; missing tags mean no optional reference quota."""
    return _tagged_text_ranges(start, stop, text_token_tags, 0, ())


REFERENCE_LIGHT_SPARSITY = 0.85


def _resolve_reference_sparsity(reference_protection):
    """Resolve the reference-protection tier; old True/Manual values
    migrate for compatibility.

    v1.7.3 tiers (the named tiers restored to their v1.6.10 semantics):

    - ``heavy enforcement`` (old ``true``): every reference block exact,
      on top of language + audio.
    - ``light`` (old ``manual``): the best ``REFERENCE_LIGHT_SPARSITY``
      fraction (15%) of each reference range, on top of language + audio.
    - ``off`` (and the v1.7.2 ``sparse refs`` / ``text+audio`` alias):
      language + audio only. The leading region (text + refs + audio under
      the video start) stays in the SPARSE region, so the asked sparsity
      ratio is reachable -- exactly v1.6.10's behavior for all three tiers.
    - ``full prefix``: the v1.7.0+ quality behavior (implicit in "Off"
      through v1.7.2) -- every row before the first video segment pinned
      exactly, refs included; the asked ratio then only applies to the
      video region.

    The quota is what the reference tier contributes: 0.0 = every block
    exact, 0.85 = the best 15%, ``None`` = the tier contributes nothing
    (``off``; under ``full prefix`` the refs are already covered by the
    prefix, and the kernel's quota subtraction handles any remainder).
    """
    if reference_protection is True:
        mode = "true"
    elif reference_protection is False or reference_protection is None:
        mode = "off"
    else:
        mode = str(reference_protection).strip().lower()
    if mode in ("heavy enforcement", "true"):
        return "heavy enforcement", 0.0
    if mode in ("light", "manual"):
        return "light", REFERENCE_LIGHT_SPARSITY
    if mode in ("full prefix", "pin prefix"):
        return "full_prefix", None
    # "off" and the v1.7.2 "sparse refs" alias: language + audio only,
    # refs run sparse (v1.6.10 semantics).
    return "off", None


def _resolve_audio_protection(protect_audio):
    """Resolve the Boolean switch and safely read workflows saved during PR #1."""
    if isinstance(protect_audio, str):
        return protect_audio.strip().lower() not in ("off", "false", "0", "no")
    return bool(protect_audio)


def _resolve_sampler_step(transformer_options):
    """Resolve the logical sampler step from ComfyUI's current/raw sigmas.

    Spectrum can forecast a sampler step without invoking the diffusion model at
    all. Counting wrapper invocations therefore counts *actual NFEs*, not sampler
    steps. ComfyUI exposes both the complete schedule (``sample_sigmas``) and the
    current raw sigma (``sigmas``), which lets SLA recover the real sampler
    position even when some intermediate model calls were skipped.
    """
    sample_sigmas = transformer_options.get("sample_sigmas")
    current_sigmas = transformer_options.get("sigmas")
    if sample_sigmas is None or current_sigmas is None:
        return None

    try:
        n_steps = len(sample_sigmas) - 1
    except TypeError:
        return None
    if n_steps < 1:
        return None

    # Keep dependency-free tests cheap and avoid requiring a Torch stub that
    # implements tensor reductions.
    if isinstance(sample_sigmas, (list, tuple)):
        current = _sequence_scalar(current_sigmas)
        if current is None:
            try:
                current = float(current_sigmas)
            except (TypeError, ValueError):
                return None
        try:
            values = [float(v) for v in sample_sigmas[:-1]]
        except (TypeError, ValueError):
            return None
        if not values:
            return None
        step_index = min(range(len(values)), key=lambda i: abs(values[i] - current))
        return step_index, n_steps

    try:
        schedule = sample_sigmas.reshape(-1)
        current = current_sigmas.reshape(-1)
        if schedule.numel() < 2 or current.numel() == 0:
            return None
        current_value = current[0].to(device=schedule.device, dtype=schedule.dtype)
        step_index = int(torch.argmin(torch.abs(schedule[:-1] - current_value)).item())
        return step_index, int(schedule.numel()) - 1
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None


def _prepare_run_state(state, transformer_options, sparsity_ratio, blkq, blkk):
    """Synchronize SLA's run state with the real sampler schedule.

    Returns ``n_steps``. When current sigma metadata is unavailable, this falls
    back to the historical invocation counter so non-standard callers remain
    compatible.
    """
    resolved = _resolve_sampler_step(transformer_options)
    if resolved is None:
        n_steps = max(1, len(transformer_options.get("sample_sigmas", [])) - 1)
        if state["step"] >= n_steps:
            if not state["summarized"] and (state["calls"] or state["dense"]):
                _summarise(state, sparsity_ratio, blkq, blkk)
            _reset_run_state(state)
        state["n_steps"] = n_steps
        state["step"] += 1
        return n_steps

    step_index, n_steps = resolved
    last_step_index = state["last_step_index"]
    new_run = (
        (state["n_steps"] not in (0, n_steps))
        or (
            last_step_index is not None
            and (
                step_index < last_step_index
                or (state["summarized"] and step_index <= last_step_index)
            )
        )
    )

    if new_run:
        if not state["summarized"] and (state["calls"] or state["dense"]):
            _summarise(state, sparsity_ratio, blkq, blkk)
        _reset_run_state(state)

    state["n_steps"] = n_steps
    state["step"] = step_index + 1
    state["last_step_index"] = step_index
    return n_steps


def _set_fp16_accum(enabled):
    """Toggle the fast fp16/bf16 matmul-reduction path (what ``--fast
    fp16_accumulation`` turns on). Missing on older torch builds, hence the
    hasattr guards -- absence just means there is nothing to disable.
    """
    backend = torch.backends.cuda.matmul
    for attr in ("allow_fp16_reduced_precision_reduction",
                 "allow_bf16_reduced_precision_reduction"):
        if hasattr(backend, attr):
            setattr(backend, attr, enabled)


def _make_wrapper(state, sparsity_ratio, blkq, blkk, dense_last_steps,
                  dense_steps=frozenset(), disable_fp16_accum=False,
                  reference_quota_enabled=False, spatch=None):
    """DIFFUSION_MODEL wrapper: per-step state, and the end-of-run summary.

    Registered once and then reused -- ComfyUI caches node outputs, so this
    closure outlives a single sampling run. Spectrum may skip diffusion-model
    calls on forecasted steps, therefore SLA derives its logical step from
    ``sample_sigmas`` + current ``sigmas`` instead of counting wrapper calls.

    ``dense_steps`` is a set of explicit 0-based step indices to force dense
    on top of the ``dense_last_steps`` tail -- useful for keeping early
    steps, which set global composition and prompt adherence, off the sparse
    path without paying for full-attention on every step.
    """

    def wrapper(executor, x, timestep, context, transformer_options={},
                minimax_payload=None, **kwargs):
        to = transformer_options
        n_steps = _prepare_run_state(
            state, to, sparsity_ratio, blkq, blkk
        )
        # Reset every step (real call, not nominal step -- Spectrum can skip
        # some), since call_idx identifies a layer by its position within one
        # step's sequence of override() calls, not across the whole run.
        state["call_idx"] = 0

        if disable_fp16_accum:
            if state["fp16_saved"] is None:
                backend = torch.backends.cuda.matmul
                state["fp16_saved"] = (
                    getattr(backend, "allow_fp16_reduced_precision_reduction", None),
                    getattr(backend, "allow_bf16_reduced_precision_reduction", None),
                )
            # Forced every call, not just once: some other node or a
            # concurrent model on the same process could flip these back on
            # between steps, and the whole point is that H3 never sees the
            # reduced-precision reduction path while this model is patched.
            _set_fp16_accum(False)

        # Preserve the historical prefix for compatibility, but current H3
        # payloads let us protect language/audio spans precisely while leaving
        # Qwen vision and visual conditioning/reference rows sparse. Motion
        # hysteresis begins only at the target-video segment.
        prefix = 0
        protected_ranges = []
        reference_ranges = []
        layout = minimax_payload.get("layout") if minimax_payload else None
        text_token_tags = (
            minimax_payload.get("text_token_tags") if minimax_payload else None
        )
        for seg in getattr(layout, "segments", ()) or ():
            if len(seg) != 3:
                continue
            start, stop, kind = seg
            if kind == "text":
                protected_ranges.extend(
                    _language_token_ranges(start, stop, text_token_tags)
                )
                if reference_quota_enabled:
                    reference_ranges.extend(
                        _vision_token_ranges(start, stop, text_token_tags)
                    )
            elif kind in ("ref_audio", "audio"):
                protected_ranges.append((int(start), int(stop)))
            elif (
                reference_quota_enabled
                and kind in ("cond", "ref_img", "ref_video", "video_ref")
            ):
                reference_ranges.append((int(start), int(stop)))
            elif kind == "video" and prefix == 0:
                prefix = int(start)
        # The per-step state is published as ONE stable object on the
        # patch (``_StepData``), not as new keys in the shared
        # ``transformer_options`` dict: that dict flows into the model
        # compiler's captured region (torch.compile + the aimdo malloc
        # graph, Comfy-Org/ComfyUI #16148), and writing fresh keys into it
        # once per step is what the compiler reports as graph breaks /
        # rogues (measured 12/8 on a 104k-token run for this node vs 0/0
        # for the core's native node, which only reads stable keys). One
        # attribute write per step; the streaming blocks and the model-
        # level override read it as a stable attribute via
        # ``_sla_step_data``.
        dense = bool(
            (dense_last_steps > 0 and state["step"] > n_steps - dense_last_steps)
            or (state["step"] - 1) in dense_steps
        )
        if spatch is not None:
            spatch.step_data = _StepData(
                dense=dense,
                prefix=prefix,
                protected_ranges=protected_ranges,
                reference_ranges=reference_ranges,
                stabilize_query_from=prefix,
            )

        # Forward minimax_payload only when H3 actually supplied one. Nothing
        # stops a user wiring this node to a non-H3 model, and every other
        # diffusion model would raise TypeError on the unexpected kwarg -- a
        # crash mid-sampling rather than the graceful no-op they should get.
        if minimax_payload is not None:
            kwargs["minimax_payload"] = minimax_payload
        try:
            out = _call_next_wrapper(
                executor,
                x,
                timestep,
                context,
                transformer_options=transformer_options,
                **kwargs,
            )
        except Exception:
            # This run is dead regardless of cause -- most commonly OOM.
            # stabilize_motion's held tensors must not survive to poison
            # the *next* attempt with the same already-scarce VRAM.
            # _reset_run_state only clears them lazily, once a new run's
            # first step is detected -- which never happens if the caller
            # does not retry with this same patched clone. Cleared here,
            # unconditionally, before the exception reaches ComfyUI.
            state["prev_lut"].clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise

        if state["step"] >= n_steps and not state["summarized"]:
            _summarise(state, sparsity_ratio, blkq, blkk)
            state["summarized"] = True
            # stabilize_motion's prev_lut only needs to survive step-to-step
            # within this run -- the whole point is comparing against *last
            # step*, not some earlier generation. Left unset it would sit on
            # its held tensors (one per layer, bounded, but real: same order
            # as a large activation) in VRAM for as long as this patched
            # model stays cached, doing nothing between separate runs.
            state["prev_lut"].clear()
            if disable_fp16_accum and state["fp16_saved"] is not None:
                orig_fp16, orig_bf16 = state["fp16_saved"]
                backend = torch.backends.cuda.matmul
                if orig_fp16 is not None:
                    backend.allow_fp16_reduced_precision_reduction = orig_fp16
                if orig_bf16 is not None:
                    backend.allow_bf16_reduced_precision_reduction = orig_bf16
                state["fp16_saved"] = None
        return out

    return wrapper


def patch_h3_sla(model, sparsity_ratio=0.90, block_size=64, min_seq_len=8192,
                 dense_last_steps=0, protect_audio=True, dense_backend="comfy_kitchen",
                 dense_steps="", disable_fp16_accum=True, stabilize_motion=False,
                 reference_protection="Off", tail_correction=False,
                 use_int8_qk=False, use_int8_pv=False, engine="triton",
                 token_aug=0, ref_bias=0.0, tau=0.0):
    """Return a clone of ``model`` whose H3 self-attention runs block-sparse.

    Weights are untouched; this only installs an attention override and a
    per-step wrapper on the clone.

    ``dense_backend`` pins every dense fall-through (short sequences,
    ``dense_last_steps``, and explicit ``dense_steps``) to a specific
    attention kernel -- default "comfy_kitchen" (Comfy Kitchen int8), since it's fast
    enough on the handful of dense steps this node runs to be worth its
    precision tradeoff there. "pytorch" pins the plain reference kernel
    instead if you want zero quantization anywhere in the dense path, at
    real cost to dense-step speed. "auto" restores the old behaviour of
    calling whatever the environment already resolved (e.g.
    ``--use-ck-attention`` or an attention-override node) -- note this can
    silently differ run to run if that global setting changes.

    ``disable_fp16_accum`` forces off the fp16/bf16 reduced-precision matmul
    reduction (what ``--fast fp16_accumulation`` enables) for the duration of
    this model's sampling run, regardless of the global launch flag --
    measured to cost quality on H3 for no throughput gain.

    ``stabilize_motion`` biases block selection toward what each layer picked
    last step (see block_map.py's ``prev_lut``), to cut down on a block
    flipping between two near-tied candidates step to step for no reason tied
    to actual content -- visible on fast motion as a faint double-exposure.
    Off by default: it's a real fix for that specific symptom, not a general
    quality dial, and adds a small amount of state to carry between steps.

    ``protect_audio`` is an all-or-nothing safety switch for language,
    reference-audio, and target-audio ranges.

    ``reference_protection`` controls a separate visual-reference quota:
    ``Off`` leaves references to global top-k (only language + audio are
    protected -- v1.6.10 semantics, the asked sparsity ratio is
    reachable), ``Heavy Enforcement`` guarantees all of them (a
    reinforcement of those blocks, not a quality tuned protection, and
    most likely unusable with max ref size mode), ``Light`` guarantees
    the best 15% of every reference range without displacing ordinary
    video choices, and ``Full Prefix`` (the v1.7.0+ quality behavior that
    was implicit in Off through v1.7.2) pins EVERY row before the first
    video segment exactly -- text + refs + audio -- so the asked ratio
    only applies to the video region and the run summary's ``pinned``
    count shows the leading region's block cost.

    ``tail_correction`` adds one pooled term per query block standing in for
    every key block ``topk`` left out, instead of plain top-k's hard zero for
    anything unselected -- see block_map.py's ``get_block_map`` docstring.
    Off by default: it's new, it costs one extra mean-pool of V plus a small
    reduction per call, and its quality effect on H3 specifically hasn't been
    validated the way ``sparsity_ratio``'s defaults have.

    ``use_int8_qk`` quantizes Q and K to int8 (per-token, dynamic scale)
    before the QK dot product on the selected topk blocks only -- PV stays
    native dtype, matching SageAttention's ``qk_int8_pv_fp16`` split rather
    than full int8 attention. UNTESTED ON HARDWARE as of this addition: the
    quantize/dequantize math was checked against exact fp32 QK scores in a
    standalone numpy harness (~1% mean relative error on synthetic data,
    numerically stable feeding the softmax), but the actual Triton kernel
    path -- launch config, register pressure, real speed and quality on H3 --
    has not been run on a GPU. Off by default for that reason alone, not
    because the math is suspect. Ignored entirely when ``engine="comfy_kitchen"``,
    which quantizes internally regardless of this flag.

    ``use_int8_pv`` independently quantizes P and V to int8 for the second
    matmul -- see ``block_sparse_attention``'s docstring for why V needs
    per-channel quantization here rather than the per-token scheme
    ``use_int8_qk`` uses, and why P itself can't be precomputed the way K/V
    can. Same UNTESTED-ON-HARDWARE caveat as ``use_int8_qk``, checked the
    same way (numpy harness against exact fp32 P@V, combined with
    ``use_int8_qk`` end-to-end against dense ground truth). Also ignored
    under ``engine="comfy_kitchen"``.

    ``engine`` picks which attention implementation runs the sparse path:
    ``"triton"`` (default) is this package's own kernel, everything else in
    this docstring applies to it. ``"comfy_kitchen"`` instead calls
    ``comfy_kitchen``'s real compiled sol_attn kernel (Comfy-Org/ComfyUI PR
    #16072, comfy-kitchen>=0.2.32) -- genuine CUDA int8 compute and a
    pooled tail gated by ``tail_correction`` same as the Triton path.
    Prefix protection, every span in ``protect_ranges``, and reference
    protection are all supported here too, by reordering K/V so the whole
    protected set is contiguous and pointing sol_attn's single ``sink_blocks``
    range at it -- exact for everything except the Light reference tier
    specifically, which becomes a query-averaged approximation instead of
    the Triton engine's true per-query-block selection; see
    ``_ck_sol_attn``'s docstring for the reasoning. ``"spark"`` (needs
    comfy-kitchen>=0.2.43) is that same kernel plus Spark-Attn key grouping:
    the regrouping starts at the first row after the protected sink, the
    pooled tail runs per query row, and ``token_aug``/``ref_bias`` are
    ignored there with one-time warnings -- see ``_make_override`` and
    ``_ck_sol_attn``. ``stabilize_motion`` has
    no equivalent regardless (sol_attn's routing is stateless per call) and
    is silently ignored with a one-time warning. All three engines fall back to
    dense the same as any other kernel failure if their kernel is
    unavailable or throws. A saved workflow with the removed ``"hybrid"``
    value is treated as ``"triton"``.

    ``token_aug`` (comfy_kitchen engine only; 0, or a multiple of 64 up to
    256) asks sol_attn to attend, exactly, up to that many individual tokens
    per query block in addition to the routed key blocks -- the
    highest-scoring ones outside the routed set. A precision-recovery
    complement to ``tail_correction`` (which folds the entire discarded tail
    into one pooled term): this rescues the best individual stragglers at
    exact attention, at a small per-call cost. 0 (the default) leaves the
    call bit-identical to the pre-change behaviour. Requires a recent
    comfy-kitchen whose sol_attn exposes the argument; older wheels log a
    one-time warning and run without it. Ignored by the triton engine.

    ``ref_bias`` (comfy_kitchen engine only; >= 0, natural-log units) adds a
    per-key attention boost to the reference blocks inside the protected
    set: their exact-branch weight is multiplied by e^ref_bias relative to
    the other exact keys, independent of their raw scores. Protection makes
    references computed exactly; this makes them weighted -- most useful in
    the early steps, when routed video blocks otherwise drown weakly-scored
    reference tokens. 0 (the default) leaves the call bit-identical to the
    pre-change behaviour. Over-weighting causes the classic over-anchoring
    failure (texture paste, identity bleed, stiff motion), so it is a dial
    to A/B, not a default. Under Light, only the reference blocks the quota
    keeps are biased; under Off there is nothing to bias. Older wheels log a
    one-time warning and run without it. Ignored by the triton engine.
    """
    if engine == "hybrid":
        log.warning(
            "[H3Utils] SLA: engine=\"hybrid\" was removed; running this "
            "saved workflow on the full-featured \"triton\" engine instead. "
            "Re-save the node to update its stored value.")
        engine = "triton"

    blkq = int(block_size)
    # BLKK=64 is not a typo. On sm_120 the 128x128 tile needs 160 KB of shared
    # memory against a ~99 KB limit and cannot launch at all; 128x64 both fits
    # and measured fastest. LightX2V picks the same split for its sage2 path on
    # non-sm90 architectures.
    blkk = 64 if blkq == 128 else blkq

    # Warm the Triton launch-config cache for this exact settings combination
    # now, at patch time, instead of letting the first real sampling call
    # discover it. That first-ever call for a given (block size, tail_
    # correction, use_int8_qk, use_int8_pv) combination tries every ladder
    # rung in block_sparse_attention, catching OutOfResources on the failing
    # ones -- a different, larger set of allocations than every later call,
    # which only launches the one cached winner. Under ComfyUI's Comfy
    # Compiler (Comfy-Org/ComfyUI PR #15861), that first call happens
    # *inside* the CUDA-graph "malloc graph" capture region H3's forward
    # wraps its block loop in, and a capture region that doesn't allocate the
    # same way twice reports as a graph break. Doing the one-time probe here,
    # before the model reaches the sampler, means the capture only ever sees
    # the already-warmed, single-config path. Only relevant to engine=
    # "triton", the only path that calls block_sparse_attention at all; a
    # failed warm-up is never fatal, since the ladder still works on the
    # first real call if this couldn't run.
    if engine == "triton":
        try:
            import comfy.model_management as _mm
            warm_launch_config(
                _mm.get_torch_device(), torch.bfloat16, blkq, blkk,
                has_tail=bool(tail_correction), use_int8_qk=bool(use_int8_qk),
                use_int8_pv=bool(use_int8_pv))
        except Exception:                              # noqa: BLE001
            log.debug("[H3Utils] SLA: kernel warm-up skipped.", exc_info=True)

    dense_fn = _resolve_backend(dense_backend)
    dense_step_set = _parse_step_spec(dense_steps)
    reference_mode, reference_sparsity = _resolve_reference_sparsity(
        reference_protection
    )
    protect_audio = _resolve_audio_protection(protect_audio)
    full_prefix = (reference_mode == "full_prefix")

    state = _new_state()
    patched = model.clone()

    # One shared per-model state object for the streaming path, the model-
    # level override and the per-step wrapper (see ``_SLAPatch``). Created
    # for every engine -- it is the carrier of ``step_data`` (the per-step
    # state published instead of writing the shared transformer_options
    # dict) even when no streaming blocks get installed.
    spatch = _SLAPatch(
        state, engine, float(sparsity_ratio), int(min_seq_len),
        bool(protect_audio), reference_sparsity,
        bool(tail_correction), int(token_aug), float(ref_bias),
        bool(stabilize_motion), full_prefix, float(tau))

    to = patched.model_options.get("transformer_options", {}).copy()
    to["optimized_attention_override"] = _make_override(
        state, float(sparsity_ratio), blkq, blkk, int(min_seq_len),
        protect_audio=protect_audio, dense_fn=dense_fn,
        stabilize_motion=bool(stabilize_motion),
        reference_sparsity=reference_sparsity,
        tail_correction=bool(tail_correction),
        use_int8_qk=bool(use_int8_qk),
        use_int8_pv=bool(use_int8_pv),
        engine=engine,
        token_aug=int(token_aug),
        ref_bias=float(ref_bias),
        spatch=spatch)
    patched.model_options["transformer_options"] = to

    patched.add_wrapper_with_key(
        "diffusion_model", "h3_sla_state",
        _make_wrapper(state, float(sparsity_ratio), blkq, blkk,
                      int(dense_last_steps), dense_steps=dense_step_set,
                      disable_fp16_accum=bool(disable_fp16_accum),
                      reference_quota_enabled=reference_sparsity is not None,
                      spatch=spatch),
    )

    # The streaming (block-level) path for the compiled engines: for an H3
    # model, sparse-eligible blocks run the 4K-chunk producer into the
    # kernel (full Q/K/V never materialized -- the long-video crash fix,
    # 2026-12-10) instead of the model-level q/k/v path. The model-level
    # override stays installed above it for everything it always handled:
    # the triton engine's sparse path, the dense gate and dense_backend
    # fallback for every engine, short sequences, dense steps, batch>1, and
    # non-H3 models -- and the block patch declines a block precisely when
    # that gate would, so the two paths can never disagree on who runs
    # sparse. Mirrors the core's own H3 sparse install (comfy_extras/
    # nodes_sparse_attention.py: make_h3_block_patch + set_model_patch_
    # replace per double_block).
    streaming_blocks = 0
    if engine in ("comfy_kitchen", "spark"):
        try:
            from comfy.ldm.minimax.model import MiniMaxH3Model
        except Exception:                              # noqa: BLE001
            MiniMaxH3Model = None
        if MiniMaxH3Model is not None:
            diffusion_model = model.get_model_object("diffusion_model")
            if isinstance(diffusion_model, MiniMaxH3Model) \
                    and getattr(diffusion_model, "blocks", None):
                # The ``spatch`` created above (before the override and
                # wrapper): one object for all three, so the per-step
                # ``step_data`` the wrapper publishes is the very value the
                # streaming blocks and the model-level override read.
                for i, block in enumerate(diffusion_model.blocks):
                    patched.set_model_patch_replace(
                        make_h3_sla_block_patch(block, i, spatch),
                        "dit", "double_block", i)
                streaming_blocks = len(diffusion_model.blocks)

    log.info(
        "[H3Utils] SLA installed | engine=%s | sparsity=%.2f | BLK=%dx%d | "
        "min_seq_len=%d | dense_last_steps=%d | dense_steps=%s | "
        "dense_backend=%s | protect_audio=%s | reference_protection=%s%s | "
        "disable_fp16_accum=%s | stabilize_motion=%s | tail_correction=%s | "
        "use_int8_qk=%s | use_int8_pv=%s | token_aug=%d | ref_bias=%.2f%s%s",
        engine, sparsity_ratio, blkq, blkk, min_seq_len, dense_last_steps,
        sorted(dense_step_set) or "-", dense_backend, protect_audio,
        reference_mode,
        ("(%.2f)" % reference_sparsity) if reference_sparsity is not None else "",
        disable_fp16_accum, stabilize_motion, bool(tail_correction),
        bool(use_int8_qk), bool(use_int8_pv), int(token_aug),
        float(ref_bias),
        (" | tau=%.2f" % float(tau)) if float(tau) > 0 else "",
        (" | streaming on %d H3 blocks" % streaming_blocks)
        if streaming_blocks else "",
    )
    return patched
