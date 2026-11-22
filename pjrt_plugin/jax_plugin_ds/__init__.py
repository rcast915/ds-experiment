"""jax_plugins.ds_lowering — JAX-side companion of the DS PJRT proxy.

The proxy reports StableHLO 1.16.3 (the pass's version), so JAX serializes
every program down to 1.16.3 before handing it over. JAX 0.12.1 lowers
lax.fmuladd (multiply-add, fusion *permitted* but not required) to
stablehlo.fma, an op 1.16.3 does not have, so any program using it fails in
JAX's serializer before the plugin sees it ("Failed to serialize StableHLO to
plugin version 1.16.3"). jnp/lax functions build polynomials with fmuladd;
erfc's default lowering (erfc_default_impl) is the case that hit this.

When the DS plugin is the CUDA backend, lower fmuladd as multiply then add,
which fmuladd's contract allows (XLA may still fuse it into an FMA when it
compiles; the DS pass turns it into a DS multiply and a DS add). lax.fma
(an explicitly fused multiply-add) is left alone and still fails to
serialize: there is no faithful 1.16.3 equivalent.

Installed by ds_setup.sh as a symlink into site-packages/jax_plugins/; JAX
calls initialize() during backend discovery.
"""
import os


def initialize():
    if "libds_pjrt_plugin" not in os.environ.get("PJRT_NAMES_AND_LIBRARY_PATHS", ""):
        return
    from jax._src.interpreters import mlir
    from jax._src.lax import lax

    fmuladd_p = getattr(lax, "fmuladd_p", None)
    if fmuladd_p is None:          # older JAX: nothing to do
        return

    def _fmuladd_unfused(ctx, a, b, c):
        return mlir.lower_fun(lambda x, y, z: lax.add(lax.mul(x, y), z),
                              multiple_results=False)(ctx, a, b, c)

    for platform in ("cuda", "rocm"):
        mlir.register_lowering(fmuladd_p, _fmuladd_unfused, platform=platform)
