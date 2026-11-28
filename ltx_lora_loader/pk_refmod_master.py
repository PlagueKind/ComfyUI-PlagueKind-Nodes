"""PK_CreateH3RefModMaster — "Create H3 RefMod Master (PK)".

A mimic of Luisacaotica's ComfyUI-MiniMaxH3Mod "Create H3 RefMod Master"
(upstream `MiniMaxH3RefModMasterExtract`), with the PK canvas fix.

Same surface, same behavior: when the upstream pack is installed the schema
is MIRRORED from the upstream class at load time (so the two stay in sync as
the pack evolves), and the visual and audio extraction, token budgeting,
bundle/save handling, and output format are all the upstream's own code.

The fix
-------
The upstream computes one shared spatial canvas anchored on reference 1 in
encode mode (scaled by ref_resolution) and center-crops EVERY reference to
it. That is structurally required for image_refs="stack" (a stacked latent is
one tensor and needs a single H/W), but the upstream applied it in
image_refs="separate" too -- where each member is its own latent with its own
H/W and needs no shared canvas -- silently center-cropping mixed-aspect
reference sets to the first input's resolution/aspect.

  * image_refs="separate"  -> the canvas is dropped (per-reference
    aspect-preserving downscale to ref_resolution, which still applies);
    each member keeps its own resolution and aspect.
  * image_refs="stack"     -> unchanged (shared canvas, anchored on ref 1),
    but the node now says so and points at 'separate' as the escape hatch.

The fix is installed by wrapping the upstream module's `_resize_ref` once,
through the class's own function globals -- the exact namespace the
upstream's extract code looks it up in, no re-import of their files.

Dependency
----------
The upstream pack is a SOFT dependency: this node always registers. With the
pack installed it mirrors the upstream's full schema and delegates to it.
Without the pack it registers a compact visual-only schema (so it stays
visible in the menu and the missing dependency is discoverable) and raises a
clear "install the pack" error only when actually executed.
"""

import nodes as comfy_nodes  # ComfyUI's own module -> global NODE_CLASS_MAPPINGS

from comfy_api.latest import io

_BACKING_NODE_KEY = "MiniMaxH3RefModMasterExtract"
_CATEGORY = "PlagueKind/minimax/refmod"
_FALLBACK_DESC = (
    "PK mimic of the upstream Create H3 RefMod Master with the canvas fix "
    "(image_refs='separate' keeps each member's own resolution/aspect; 'stack' "
    "is unchanged and now announced). NOTE: ComfyUI-MiniMaxH3Mod is not "
    "installed -- this fallback registers the inputs, but executing requires "
    "the upstream pack.")

# Active only inside our execute() call, around the upstream delegation.
_PK_CTX = {"separate": False}

# Mirror of upstream core.MODE_ALIASES (exact strings, case-sensitive) --
# keep in sync if the pack renames modes again.
_MODE_ALIASES = {"full": "encode", "pooled": "training",
                 "Full Reference": "encode", "Compressed Reference": "training"}


def _normalize_mode(mode):
    return _MODE_ALIASES.get(mode, mode)


def _ensure_canvas_fix(g):
    """Wrap the upstream's _resize_ref so a shared canvas is ignored while
    _PK_CTX['separate'] is set. Idempotent; `g` is the upstream module dict."""
    if g.get("_pk_canvas_fix"):
        return
    orig = g["_resize_ref"]

    def _fixed(image, short_edge, canvas=None):
        if canvas is not None and _PK_CTX["separate"]:
            canvas = None  # separate members: keep each ref's own geometry
        return orig(image, short_edge, canvas)

    g["_resize_ref"] = _fixed
    g["_pk_canvas_fix"] = True


class PK_CreateH3RefModMaster(io.ComfyNode):
    _upstream_master = None
    _upstream_g = None
    _resolved = False

    @classmethod
    def _resolve(cls):
        """Find the upstream Master class in ComfyUI's global node registry
        (populated when ComfyUI-MiniMaxH3Mod loads; its directory sorts
        before plaguekind-nodes, so the entry is present by the time we run).
        Never raises -- a missing pack means fallback registration, not a
        node that vanishes from the menu."""
        if cls._resolved:
            return
        cls._resolved = True
        master = comfy_nodes.NODE_CLASS_MAPPINGS.get(_BACKING_NODE_KEY)
        if master is not None:
            cls._upstream_master = master
            # The classmethod's real function: its __globals__ is the exact
            # module dict the upstream extract code runs in, so patching
            # '_resize_ref' there can't miss the code path (and it avoids
            # any module-name shadowing between their 'nodes' and ComfyUI's
            # own 'nodes').
            cls._upstream_g = master.execute.__func__.__globals__
        else:
            print("[PlagueKind | PK H3 RefMod Master] ComfyUI-MiniMaxH3Mod is not "
                  "installed -- registering a fallback schema; execute() will require "
                  "the pack.")

    @classmethod
    def _fallback_schema(cls):
        """Compact visual-only schema used when the upstream pack is absent.
        Input names/defaults mirror the upstream so a workflow built against
        the fallback lines up once the pack is installed."""
        return io.Schema(
            node_id="PK_CreateH3RefModMaster",
            display_name="Create H3 RefMod Master (PK)",
            description=_FALLBACK_DESC,
            category=_CATEGORY,
            inputs=[
                io.Autogrow.Input("refs_image", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_image",
                            tooltip="Reference still: one image of the concept "
                                    "(angle / expression / outfit). Optional -- "
                                    "leave empty when using video refs and/or a "
                                    "folder bundle. 'separate' keeps each ref's "
                                    "own resolution; 'stack' center-crops to a "
                                    "shared canvas anchored on the first ref."),
                        prefix="refs_image_", min=0, max=16)),
                io.Autogrow.Input("refs_video", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_video",
                            tooltip="Reference video frames [T,H,W,C] (a "
                                    "multi-frame batch = a video ref with "
                                    "motion). Optional -- leave empty when using "
                                    "image refs and/or a folder bundle."),
                        prefix="refs_video_", min=0, max=8)),
                io.Custom("H3_REF_LIST").Input("refs_bundle", optional=True,
                    tooltip="All images/videos from a Load H3 RefMod Folder node, "
                            "appended after the autogrow refs (bulk extraction). "
                            "Requires ComfyUI-MiniMaxH3Mod."),
                io.Vae.Input("vae", optional=True,
                    tooltip="The MiniMax H3 video VAE (same as the official H3 "
                            "ref2video node). Required at execution."),
                io.String.Input("name", default="my_concept",
                    tooltip="Saved mod name (appears in the Load H3 RefMods "
                            "dropdown after a reload)."),
                io.Combo.Input("mode", default="Compressed Reference",
                    options=["Compressed Reference", "Full Reference"],
                    tooltip="Full Reference stores the VAE encode; Compressed "
                            "Reference pools it to a grid."),
                io.Int.Input("ref_resolution", default=1024, min=256, max=2048,
                    tooltip="Target short edge in px (downscale only, never "
                            "upscale)."),
                io.Int.Input("max_tokens", default=5120, min=0,
                    tooltip="Hard cap on the total tokens the mod injects (0 = "
                            "no cap)."),
                io.Boolean.Input("save", default=True,
                    tooltip="Save the mod to models/refmods/ so Load H3 RefMods "
                            "can pick it up later."),
                io.String.Input("subfolder", default="", optional=True,
                    tooltip="Optional folder inside models/refmods."),
                io.String.Input("description", default="",
                    tooltip="Optional text describing the concept (stored in "
                            "the mod; documentation only)."),
                io.Combo.Input("extraction_preset", default="manual", optional=True,
                    options=["manual", "identity_encode", "style_experimental",
                             "motion_sequence"],
                    tooltip="Preset extraction behavior (upstream semantics)."),
                io.Combo.Input("image_refs", default="stack", optional=True,
                    options=["stack", "separate"],
                    tooltip="stack: all references become one video-kind ref. "
                            "separate: each reference is its own member, each "
                            "keeping its own resolution/aspect (the PK canvas "
                            "fix; the upstream center-cropped every ref to "
                            "reference 1's canvas)."),
            ],
            outputs=[
                io.Custom("H3_REF_MODS").Output("mods",
                    tooltip="The extracted RefMod bundle (same type as the "
                            "upstream nodes; feed it to the Load H3 RefMods "
                            "chain)."),
                io.String.Output("details"),
            ],
        )

    @classmethod
    def define_schema(cls):
        cls._resolve()
        if cls._upstream_master is None:
            return cls._fallback_schema()
        schema = cls._upstream_master.define_schema()
        schema.node_id = "PK_CreateH3RefModMaster"
        schema.display_name = "Create H3 RefMod Master (PK)"
        schema.category = _CATEGORY  # group with the other PK nodes, not the upstream pack
        schema.description = (
            "PK mimic of the upstream Create H3 RefMod Master, with the canvas "
            "fix. image_refs='separate': each member keeps its own resolution/"
            "aspect (per-reference downscale to ref_resolution) instead of the "
            "upstream center-cropping every reference to reference 1's canvas. "
            "image_refs='stack': unchanged shared canvas (a stacked latent needs "
            "one H/W), now announced in the console. Same inputs, same bundles, "
            "same save behavior as upstream.")
        return schema

    @classmethod
    def execute(cls, **kwargs):
        cls._resolve()
        if cls._upstream_master is None:
            raise ValueError(
                "Create H3 RefMod Master (PK) requires the ComfyUI-MiniMaxH3Mod "
                "pack (custom_nodes/ComfyUI-MiniMaxH3Mod) to be installed -- "
                "this node delegates the extraction to its upstream classes. "
                "Install the pack and restart ComfyUI, or use the upstream "
                "'Create H3 RefMod Master' node.")
        _ensure_canvas_fix(cls._upstream_g)

        # Mirror the upstream's own resolution of preset/mode/separate so the
        # console notice (and the fix gate) match what the upstream actually
        # does. The canvas only exists for resolved mode=='encode' with more
        # than one source; the fix is only needed there. The master forces
        # encode for 'identity_encode' and training for the other presets;
        # only 'manual' keeps the user's mode, which the extract node then
        # normalizes (exact-string alias table, see _normalize_mode).
        preset = str(kwargs.get("extraction_preset") or "manual")
        if preset == "identity_encode":
            resolved_encode = True
        elif preset in ("style_experimental", "motion_sequence"):
            resolved_encode = False
        elif preset == "manual":
            resolved_encode = _normalize_mode(str(kwargs.get("mode") or "training")) == "encode"
        else:  # unknown preset: the master falls back to training + manual
            resolved_encode = _normalize_mode(str(kwargs.get("mode") or "training")) == "encode"
        separate = (
            (kwargs.get("image_refs") or "stack") == "separate"
            and not (bool(kwargs.get("merge")) and not resolved_encode)
        )
        n_sources = (
            sum(1 for v in (kwargs.get("refs_image") or {}).values() if v is not None)
            + sum(1 for v in (kwargs.get("refs_video") or {}).values() if v is not None)
            + sum(1 for v in (kwargs.get("refs_bundle") or []) if v is not None)
            + sum(1 for k, v in kwargs.items() if v is not None
                  and (k == "image" or k.startswith(("ref_image_", "ref_video_"))))
        )

        _PK_CTX["separate"] = separate and resolved_encode
        if resolved_encode and n_sources > 1:
            if separate:
                print("[PlagueKind | PK H3 RefMod Master] separate mode: each member "
                      "keeps its own resolution/aspect (canvas fix active -- the "
                      "upstream would have center-cropped every reference to "
                      "reference 1's canvas)")
            else:
                print(f"[PlagueKind | PK H3 RefMod Master] stack mode: {n_sources} refs "
                      "share one canvas anchored on ref 1 (a stacked latent needs a "
                      "single H/W); aspect-mismatched refs will be center-cropped -- "
                      "use image_refs='separate' to keep each ref's own resolution")
        try:
            return cls._upstream_master.execute(**kwargs)
        finally:
            _PK_CTX["separate"] = False


NODE_CLASS_MAPPINGS = {
    "PK_CreateH3RefModMaster": PK_CreateH3RefModMaster,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PK_CreateH3RefModMaster": "Create H3 RefMod Master (PK)",
}
