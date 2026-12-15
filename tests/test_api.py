# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tesseract_jax import apply_tesseract


def pytree_apply_impl(inputs: dict) -> dict:
    """JAX-traceable version of pytree_tesseract apply function."""
    x = inputs["alpha"]["x"]  # shape (3,)
    y = inputs["alpha"]["y"]  # shape (4,)
    z = inputs["beta"]["z"]  # shape (5,)
    u = inputs["beta"]["gamma"]["u"]  # shape (6,)
    v = inputs["beta"]["gamma"]["v"]  # shape (7,)
    d0 = inputs["delta"][0]  # shape (8,)
    d1 = inputs["delta"][1]  # shape (9,)
    k = inputs["epsilon"]["k"]  # shape (2,)
    m = inputs["epsilon"]["m"]  # shape (10,)
    z0 = inputs["zeta"][0]  # shape (11,)
    z1 = inputs["zeta"][1]  # shape (12,)

    # Complex operations with non-element-wise ops for non-trivial Jacobians
    # Since inputs have different shapes, we need to broadcast/slice appropriately

    # Element-wise terms (broadcast to shape 3)
    term1 = x * y[:3]
    # Dot product - couples all elements (use first 5 elements of v)
    term2 = jnp.dot(z, v[:5])
    # Reductions - each output depends on all input elements
    term3 = u.sum()
    # Mixed reduction and element-wise (broadcast to shape 3)
    term4 = d0[:3] * d1.mean()
    # Non-linear with reduction (broadcast to shape 3)
    term5 = jnp.exp(jnp.clip(k.sum() * 0.1, -5, 5)) * m[:3]

    result = term1 + term2 + term3 + term4 + term5 + z0[:3] + z1[:3]

    # Dictionary outputs with various coupling
    result_dict = {
        "a": x + y[:3] + z.mean(),  # shape (3,), reduction couples z to outputs
        "b": z
        + u[:5]
        + jnp.outer(x[:1], y[:1]).sum(),  # shape (5,), outer product coupling
    }

    # List outputs with reductions and cross-terms
    result_list = [
        d0[:7] + v + u.mean(),  # shape (7,), reduction couples all u elements
        d1[:6] + u + jnp.sum(d0[:6] * v[:6]),  # shape (6,), dot-product-like coupling
    ]

    return {
        "metadata": x[:2] + y[:2],  # shape (2,)
        "result": result,  # shape (3,)
        "result_dict": result_dict,
        "result_list": result_list,
    }


# Parametrization for testing different subsets of differentiable inputs
# This includes subsets of non pydantic model dicts
# and lists
DIFFABLE_PATHS_PARAMS = pytest.mark.parametrize(
    "diffable_paths",
    [
        ["alpha.x"],
        ["beta.gamma.v"],
        ["delta.0"],
        ["alpha.x", "alpha.y"],
        ["delta.0", "delta.1"],
        [
            "alpha.x",
            "alpha.y",
            "beta.z",
            "beta.gamma.u",
            "beta.gamma.v",
            "delta.0",
            "delta.1",
        ],
    ],
    ids=["single_x", "single_v", "single_list", "pair_xy", "pair_list", "all_inputs"],
)


def path_to_str(path):
    """Convert JAX tree path to string like 'alpha.x' or 'delta.0'."""
    parts = []
    for key in path:
        if hasattr(key, "key"):
            parts.append(key.key)
        elif hasattr(key, "idx"):
            parts.append(str(key.idx))
        else:
            parts.append(str(key))
    return ".".join(parts)


def filter_by_paths(inputs, paths_to_keep):
    """Filter pytree keeping only specified paths."""
    # mark entries not in paths_to_keep as None
    paths_set = set(paths_to_keep)

    def filter_fn(path, x):
        path_str = path_to_str(path)
        return x if path_str in paths_set else None

    filtered = jax.tree_util.tree_map_with_path(filter_fn, inputs)

    # Recursively remove None values from the tree
    def remove_nones(tree):
        if isinstance(tree, dict):
            result = {}
            for k, v in tree.items():
                cleaned = remove_nones(v)
                if cleaned is not None:
                    result[k] = cleaned
            return result if result else None

        elif isinstance(tree, (list, tuple)):
            result = []
            for v in tree:
                cleaned = remove_nones(v)
                if cleaned is not None:
                    result.append(cleaned)
            return type(tree)(result) if result else None
        return tree

    return remove_nones(filtered) or {}


def split_by_paths(inputs, diffable_paths):
    """Split inputs into diffable and non-diffable parts based on path list."""
    # Get all paths from inputs
    all_paths = set()
    jax.tree_util.tree_map_with_path(
        lambda path, x: all_paths.add(path_to_str(path)), inputs
    )

    diffable_paths_set = set(diffable_paths)
    non_diffable_paths = all_paths - diffable_paths_set

    diffable = filter_by_paths(inputs, diffable_paths)
    non_diffable = filter_by_paths(inputs, non_diffable_paths)
    return diffable, non_diffable


def merge_dicts(d1, d2):
    """Merge two dicts recursively. Assumes disjoint leaf keys.

    Lists are merged by concatenation, so ordering is only preserved when
    d1 contains the lower-indexed elements and d2 the higher-indexed ones.
    """
    if not isinstance(d1, dict) or not isinstance(d2, dict):
        return d1 if d1 is not None else d2

    result = {}
    all_keys = set(d1.keys()) | set(d2.keys())

    for key in all_keys:
        if (
            key in d1
            and key in d2
            and isinstance(d1[key], list)
            and isinstance(d2[key], list)
        ):
            result[key] = d1[key] + d2[key]
        elif key in d1 and key in d2:
            result[key] = merge_dicts(d1[key], d2[key])
        elif key in d1:
            result[key] = d1[key]
        else:
            result[key] = d2[key]

    return result


@pytest.mark.parametrize("use_jit", [True, False])
def test_pytree_tesseract_primal(pytree_tess, pytree_tess_inputs, use_jit):
    """Test the primal (apply) endpoint of pytree_tesseract."""

    def f(inputs):
        return apply_tesseract(pytree_tess, inputs=inputs)

    if use_jit:
        f = jax.jit(f)

    _ = f(pytree_tess_inputs)


@pytest.mark.parametrize("use_jit", [True, False])
@DIFFABLE_PATHS_PARAMS
def test_pytree_tesseract_jvp(pytree_tess, pytree_tess_inputs, use_jit, diffable_paths):
    """Test the JVP endpoint of pytree_tesseract."""
    diffable_inputs, non_diffable_inputs = split_by_paths(
        pytree_tess_inputs, diffable_paths
    )

    def f(diffable_inputs):
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        return apply_tesseract(pytree_tess, inputs=inputs)

    def f_raw(diffable_inputs):
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        return pytree_apply_impl(inputs)

    if use_jit:
        f = jax.jit(f)
        f_raw = jax.jit(f_raw)

    primal, jvp = jax.jvp(f, (diffable_inputs,), (diffable_inputs,))
    primal_raw, jvp_raw = jax.jvp(f_raw, (diffable_inputs,), (diffable_inputs,))

    # Verify primal results match raw implementation
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5),
        primal,
        primal_raw,
    )

    # Verify metadata derivatives are NaN (non-differentiable output)
    assert jnp.all(jnp.isnan(jvp["metadata"])), "metadata derivatives should be NaN"

    # Verify other output derivatives match raw implementation
    jvp_without_metadata = {k: v for k, v in jvp.items() if k != "metadata"}
    jvp_raw_without_metadata = {k: v for k, v in jvp_raw.items() if k != "metadata"}
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5),
        jvp_without_metadata,
        jvp_raw_without_metadata,
    )


@pytest.mark.parametrize("use_jit", [True, False])
@DIFFABLE_PATHS_PARAMS
def test_pytree_tesseract_vjp(pytree_tess, pytree_tess_inputs, use_jit, diffable_paths):
    """Test the VJP endpoint of pytree_tesseract.

    Tests three strategies for handling non-differentiable outputs in VJP:
    1. Pop strategy: remove metadata from the output before calling vjp
    2. Aux strategy: return metadata as a JAX auxiliary value using has_aux=True
    3. Stop-gradient strategy: wrap metadata in stop_gradient so JAX produces ad.Zero
       cotangent automatically, allowing the full primal to be passed as cotangent
    Also tests error handling: passing a non-symbolic-zero cotangent for a
    non-differentiable output raises a ValueError.
    """
    diffable_inputs, non_diffable_inputs = split_by_paths(
        pytree_tess_inputs, diffable_paths
    )

    def f_aux(diffable_inputs):
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        res = apply_tesseract(pytree_tess, inputs=inputs)
        # remove metadata from output since it's non-differentiable and will be NaN in JVP/VJP
        return (res["result"], res["result_dict"], res["result_list"]), res["metadata"]

    def f_pop(diffable_inputs):
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        res = apply_tesseract(pytree_tess, inputs=inputs)
        # remove metadata from output since it's non-differentiable and will be NaN in JVP/VJP
        res.pop("metadata")
        return res

    def f_full(diffable_inputs):
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        res = apply_tesseract(pytree_tess, inputs=inputs)
        return res  # keep metadata in output (used for error testing below)

    def f_stop_grad(diffable_inputs):
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        res = apply_tesseract(pytree_tess, inputs=inputs)
        # stop_gradient makes JAX produce ad.Zero cotangent for metadata automatically
        res["metadata"] = jax.lax.stop_gradient(res["metadata"])
        return res

    def f_raw(diffable_inputs):
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        res = pytree_apply_impl(inputs)
        res.pop("metadata")
        return res

    if use_jit:
        f_pop = jax.jit(f_pop)
        f_aux = jax.jit(f_aux)
        f_stop_grad = jax.jit(f_stop_grad)
        f_raw = jax.jit(f_raw)

    (primal_pop, f_vjp_pop) = jax.vjp(f_pop, diffable_inputs)
    (primal_aux, f_vjp_aux, _aux_metadata) = jax.vjp(
        f_aux, diffable_inputs, has_aux=True
    )
    (primal_stop, f_vjp_stop) = jax.vjp(f_stop_grad, diffable_inputs)
    (primal_raw, f_vjp_raw) = jax.vjp(f_raw, diffable_inputs)
    (primal_full, f_vjp_full) = jax.vjp(f_full, diffable_inputs)

    if use_jit:
        f_vjp_pop = jax.jit(f_vjp_pop)
        f_vjp_aux = jax.jit(f_vjp_aux)
        f_vjp_stop = jax.jit(f_vjp_stop)
        f_vjp_raw = jax.jit(f_vjp_raw)

    vjp_pop = f_vjp_pop(primal_pop)
    # f_aux returns a tuple (result, result_dict, result_list); use matching cotangent
    cotangent_for_aux = (
        primal_pop["result"],
        primal_pop["result_dict"],
        primal_pop["result_list"],
    )
    vjp_aux = f_vjp_aux(cotangent_for_aux)
    # stop_gradient makes JAX produce ad.Zero for metadata's cotangent automatically,
    # so the full primal (including non-zero metadata) can be passed directly
    vjp_stop = f_vjp_stop(primal_stop)
    vjp_raw = f_vjp_raw(primal_raw)

    # Verify results match raw implementation
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5),
        primal_pop,
        primal_raw,
    )
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5),
        vjp_pop,
        vjp_raw,
    )

    # Verify aux strategy gives same differentiable primals and gradients as pop strategy
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5),
        primal_aux,
        (primal_pop["result"], primal_pop["result_dict"], primal_pop["result_list"]),
    )
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5),
        vjp_aux,
        vjp_pop,
    )

    # Verify stop-gradient strategy gives same gradients as pop strategy
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5),
        vjp_stop,
        vjp_pop,
    )

    # Test error handling: cotangent with wrong tree structure should raise ValueError
    primal_with_metadata = primal_pop.copy()
    primal_with_metadata["metadata"] = np.array([1.0, 2.0], dtype="float32")

    with pytest.raises(ValueError, match=r"(?i)unexpected tree structure"):
        f_vjp_pop(primal_with_metadata)

    # Test error handling: any non-symbolic-zero cotangent for a non-diff output raises.
    # This includes both zeros (jnp.zeros_like) and non-zeros — only ad.Zero (from
    # stop_gradient or unused outputs) is accepted.
    with pytest.raises(ValueError, match=r"(?i)non-symbolic-zero"):
        f_vjp_full({**primal_full, "metadata": jnp.zeros_like(primal_full["metadata"])})

    with pytest.raises(ValueError, match=r"(?i)non-symbolic-zero"):
        f_vjp_full({**primal_full, "metadata": jnp.ones_like(primal_full["metadata"])})


@pytest.mark.parametrize("use_jit", [True, False])
@pytest.mark.parametrize("jac_direction", ["fwd", "rev"])
@DIFFABLE_PATHS_PARAMS
def test_pytree_tesseract_jacobian(
    pytree_tess, pytree_tess_inputs, use_jit, jac_direction, diffable_paths
):
    """Test the Jacobian endpoint of pytree_tesseract using jacfwd and jacrev.

    Forward mode (jacfwd):
    - Verifies that metadata derivatives are NaN (non-differentiable output)
    - Validates that differentiable output Jacobians match raw implementation

    Reverse mode (jacrev):
    - Tests that excluding metadata from outputs (using closure) produces correct gradients
    - Demonstrates that including metadata in outputs raises a ValueError (non-diff output
      must be excluded via pop/has_aux or wrapped with stop_gradient)
    """
    diffable_inputs, non_diffable_inputs = split_by_paths(
        pytree_tess_inputs, diffable_paths
    )

    def f(diffable_inputs):
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        return apply_tesseract(
            pytree_tess, inputs=inputs, vmap_method="auto_experimental"
        )

    def f_closure(diffable_inputs):
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        res = apply_tesseract(
            pytree_tess, inputs=inputs, vmap_method="auto_experimental"
        )
        res.pop("metadata")
        return res

    def f_raw(diffable_inputs):
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        return pytree_apply_impl(inputs)

    def f_raw_closure(diffable_inputs):
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        res = pytree_apply_impl(inputs)
        res.pop("metadata")
        return res

    if jac_direction == "fwd":
        f_jac = jax.jacfwd(f)
        f_jac_closure = jax.jacfwd(f_closure)
        f_jac_raw = jax.jacfwd(f_raw)
        f_jac_raw_closure = jax.jacfwd(f_raw_closure)
    else:
        f_jac = jax.jacrev(f)
        f_jac_closure = jax.jacrev(f_closure)
        f_jac_raw = jax.jacrev(f_raw)
        f_jac_raw_closure = jax.jacrev(f_raw_closure)

    if use_jit:
        f_jac_closure = jax.jit(f_jac_closure)
        f_jac_raw_closure = jax.jit(f_jac_raw_closure)
        if jac_direction == "fwd":
            f_jac = jax.jit(f_jac)
            f_jac_raw = jax.jit(f_jac_raw)

    jac_closure = f_jac_closure(diffable_inputs)
    jac_raw_closure = f_jac_raw_closure(diffable_inputs)

    if jac_direction == "fwd":
        jac = f_jac(diffable_inputs)
        jac_raw = f_jac_raw(diffable_inputs)

        # Verify metadata Jacobian rows are NaN (non-differentiable output in forward mode)
        # jac["metadata"] contains derivatives of metadata w.r.t. all inputs
        def check_nan(x):
            assert jnp.all(jnp.isnan(x)), (
                "metadata Jacobian should be NaN in forward mode"
            )

        jax.tree.map(check_nan, jac["metadata"])

        # Verify other output Jacobians match raw implementation
        jac_without_metadata = {k: v for k, v in jac.items() if k != "metadata"}
        jac_raw_without_metadata = {k: v for k, v in jac_raw.items() if k != "metadata"}
        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5),
            jac_without_metadata,
            jac_raw_without_metadata,
        )
    else:
        # Reverse mode: jacrev on f (which returns metadata) raises ValueError because
        # jacrev probes each output with a concrete unit cotangent, triggering the
        # non-symbolic-zero cotangent check for the non-diff metadata output.
        with pytest.raises(ValueError, match=r"(?i)non-symbolic-zero"):
            f_jac(diffable_inputs)

        # Correct approach: use closure (pop) to exclude metadata from the output
        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5),
            jac_closure,
            jac_raw_closure,
        )


@pytest.mark.parametrize("use_jit", [True, False])
@pytest.mark.parametrize("mode", ["fwd", "rev"])
@DIFFABLE_PATHS_PARAMS
def test_pytree_tesseract_nondiffable_input(
    pytree_tess, pytree_tess_inputs, use_jit, mode, diffable_paths
):
    """Test that non-differentiable inputs in closure don't get included in VJP/JVP for pytree."""
    # Split inputs into differentiable and non-differentiable based on test parameters
    diffable_inputs, non_diffable_inputs = split_by_paths(
        pytree_tess_inputs, diffable_paths
    )

    def loss_fn(diffable_inputs):
        # Merge differentiable and non-differentiable inputs
        pytree_fn: jax.Callable = lambda diffable_inputs: apply_tesseract(
            pytree_tess,
            inputs=merge_dicts(diffable_inputs, non_diffable_inputs),
        )

        result = pytree_fn(diffable_inputs)["result"]
        metadata = pytree_fn(diffable_inputs)["metadata"]
        # test stoping gradients work
        metadata = jax.lax.stop_gradient(metadata)
        return jnp.sum(result**2 + metadata.sum())

    def loss_fn_raw(diffable_inputs):
        # Raw implementation using pytree_apply_impl
        inputs = merge_dicts(diffable_inputs, non_diffable_inputs)
        result = pytree_apply_impl(inputs)["result"]
        metadata = pytree_apply_impl(inputs)["metadata"]
        metadata = jax.lax.stop_gradient(metadata)
        return jnp.sum(result**2 + metadata.sum())

    if use_jit:
        loss_fn = jax.jit(loss_fn)
        loss_fn_raw = jax.jit(loss_fn_raw)

    if mode == "fwd":
        # Forward mode: JVP
        # Non-differentiable inputs are in closure, testing that Tesseract correctly
        # handles them as non-differentiable even when they become tracers
        primal, tangent = jax.jvp(loss_fn, (diffable_inputs,), (diffable_inputs,))
        primal_raw, tangent_raw = jax.jvp(
            loss_fn_raw, (diffable_inputs,), (diffable_inputs,)
        )

        # Verify results match raw implementation
        np.testing.assert_allclose(primal, primal_raw, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(tangent, tangent_raw, rtol=1e-5, atol=1e-5)
    else:
        # Reverse mode: VJP via grad
        # Non-differentiable inputs are in closure, testing that Tesseract correctly
        # handles them as non-differentiable even when they become tracers
        value_and_grad_fn = jax.value_and_grad(loss_fn)
        value_and_grad_fn_raw = jax.value_and_grad(loss_fn_raw)

        value, grad = value_and_grad_fn(diffable_inputs)
        value_raw, grad_raw = value_and_grad_fn_raw(diffable_inputs)

        # Verify results match raw implementation
        np.testing.assert_allclose(value, value_raw, rtol=1e-5, atol=1e-5)
        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5),
            grad,
            grad_raw,
        )


@pytest.mark.parametrize("use_jit", [True, False])
@pytest.mark.parametrize("mode", ["fwd", "rev"])
def test_vectoradd_tesseract_nondiffable_input(vectoradd_tess, use_jit, mode):
    """Test handling of non-differentiable inputs.

    Correct strategies (closure, argnums, stop_gradient) produce correct gradients.
    Providing a tangent/gradient for a non-differentiable input raises ValueError.
    """
    a = np.array([1.0, 2.0, 3.0], dtype="float32")
    b = np.array([4.0, 5.0, 6.0], dtype="float32")

    # Closure strategy: b is captured from outer scope, not a function argument
    def loss_fn_closure(a):
        return jnp.sum(apply_tesseract(vectoradd_tess, inputs=dict(a=a, b=b))["c"] ** 2)

    # stop_gradient strategy: b is an argument but stop_gradient blocks its tangent
    def loss_fn_stop_grad(a, b):
        b = jax.lax.stop_gradient(b)
        return jnp.sum(apply_tesseract(vectoradd_tess, inputs=dict(a=a, b=b))["c"] ** 2)

    # loss_fn takes both a and b as arguments (used for error testing below)
    def loss_fn(a, b):
        return jnp.sum(apply_tesseract(vectoradd_tess, inputs=dict(a=a, b=b))["c"] ** 2)

    def loss_fn_raw(a):
        c = a + b  # b treated as constant (same semantics as non-diff schema)
        return jnp.sum(c**2)

    if use_jit:
        loss_fn_closure = jax.jit(loss_fn_closure)
        loss_fn_stop_grad = jax.jit(loss_fn_stop_grad)
        loss_fn_raw = jax.jit(loss_fn_raw)

    if mode == "fwd":
        # Closure strategy: only provide tangent for a
        primal, tangent = jax.jvp(loss_fn_closure, (a,), (a,))
        primal_raw, tangent_raw = jax.jvp(loss_fn_raw, (a,), (a,))
        np.testing.assert_allclose(primal, primal_raw, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(tangent, tangent_raw, rtol=1e-5, atol=1e-5)

        # stop_gradient strategy: b has stop_gradient applied before apply_tesseract
        primal_sg, tangent_sg = jax.jvp(loss_fn_stop_grad, (a, b), (a, b))
        np.testing.assert_allclose(primal_sg, primal_raw, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(tangent_sg, tangent_raw, rtol=1e-5, atol=1e-5)

        # Error: providing a non-symbolic-zero tangent for non-diff b raises ValueError
        with pytest.raises(ValueError, match=r"(?i)non-symbolic-zero tangent"):
            jax.jvp(loss_fn, (a, b), (a, b))
    else:
        # Closure strategy: only differentiate w.r.t. a
        value_and_grad_fn = jax.value_and_grad(loss_fn_closure)
        value_and_grad_fn_raw = jax.value_and_grad(loss_fn_raw)

        value, grad = value_and_grad_fn(a)
        value_raw, grad_raw = value_and_grad_fn_raw(a)
        np.testing.assert_allclose(value, value_raw, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(grad, grad_raw, rtol=1e-5, atol=1e-5)

        # stop_gradient strategy: b has stop_gradient applied, argnums covers both
        value_sg, grad_sg = jax.value_and_grad(loss_fn_stop_grad)(a, b)
        np.testing.assert_allclose(value_sg, value_raw, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(grad_sg, grad_raw, rtol=1e-5, atol=1e-5)

        # Error: requesting gradient for non-diff b raises ValueError
        with pytest.raises(ValueError, match=r"(?i)non-symbolic-zero tangent"):
            jax.value_and_grad(loss_fn, argnums=1)(a, b)


def rosenbrock(x: float, y: float, a: float = 1.0, b: float = 100.0) -> float:
    return (a - x) ** 2 + b * (y - x**2) ** 2


@pytest.mark.parametrize("use_jit", [True, False])
def test_univariate_tesseract_loss_and_grad(univariate_tess, use_jit):
    """Test Tesseract with loss function, parameterized for JIT and forward/backward modes."""
    x = np.array(1.0, dtype="float64")
    y = np.array(2.0, dtype="float64")

    # First verify forward pass
    result = apply_tesseract(univariate_tess, inputs=dict(x=x, y=y))["result"]
    expected = rosenbrock(x, y, a=1.0, b=100.0)
    assert np.allclose(result, expected), (
        f"Forward pass mismatch: {result} vs {expected}"
    )

    def loss_fn(x, y):
        univariate_fn_x = lambda x: apply_tesseract(
            univariate_tess,
            inputs=dict(
                x=x,
                y=y,
            ),
        )

        c = univariate_fn_x(x)["result"]

        return jnp.sum((c) ** 2)

    def loss_fn_raw(x, y):
        c = rosenbrock(x, y, a=1.0, b=100.0)
        return jnp.sum((c) ** 2)

    if use_jit:
        loss_fn = jax.jit(loss_fn)
        loss_fn_raw = jax.jit(loss_fn_raw)

    # Test loss computation
    loss = loss_fn(x, y)
    loss_raw = loss_fn_raw(x, y)
    assert np.allclose(loss, loss_raw), f"Loss mismatch: {loss} vs {loss_raw}"

    # Test gradient computation
    grad_fn = jax.grad(loss_fn)
    grad_fn_raw = jax.grad(loss_fn_raw)

    if use_jit:
        grad_fn = jax.jit(grad_fn)
        grad_fn_raw = jax.jit(grad_fn_raw)

    grad = grad_fn(x, y)
    grad_raw = grad_fn_raw(x, y)

    assert np.allclose(grad, grad_raw), f"Gradient mismatch: {grad} vs {grad_raw}"


def test_vjp_with_static_input_between_arrays(static_input_tess):
    """Regression test: VJP with a static input that sorts between array inputs.

    When a Tesseract has a static input whose name sorts alphabetically
    between two array inputs (e.g. "a" < "scale" < "z"), the static entry
    sits between the arrays in JAX's flat input list. The VJP output
    reconstruction loop must bounds-check correctly to avoid index errors.

    See https://github.com/pasteurlabs/tesseract-jax/pull/159 for details on the original bug.
    """

    def loss(a, z):
        out = apply_tesseract(static_input_tess, {"a": a, "z": z, "scale": 2})
        return out["result"]

    def loss_raw(a, z):
        return 2.0 * jnp.sum(a**2 + z**2)

    a = np.ones(4, dtype="float32")
    z = np.ones(4, dtype="float32")

    grad = jax.jit(jax.grad(loss, argnums=0))(a, z)
    grad_raw = jax.jit(jax.grad(loss_raw, argnums=0))(a, z)

    np.testing.assert_allclose(grad, grad_raw, rtol=1e-5)


@pytest.mark.parametrize(
    "vmap_method", ["sequential", "auto_experimental", "expand_dims", "broadcast_all"]
)
def test_vmap_of_grad_agrees_across_vmap_methods(batched_tess, vmap_method):
    """Per-example gradients must agree with the unbatched gradient.

    Under ``vmap(grad(f))`` the vjp bind gets batched primals but an unbatched
    cotangent, which the vectorized strategies must send with the batch size
    of the outputs it belongs to. ``y`` is unbatched yet differentiated, so it
    needs a batch dimension too to get one gradient per example rather than
    their sum.
    """

    def loss(x, y):
        out = apply_tesseract(batched_tess, {"x": x, "y": y}, vmap_method=vmap_method)
        return out["result"].sum()

    grad = jax.grad(loss, argnums=(0, 1))
    xs = jnp.stack([jnp.arange(3.0) * s for s in (1.0, 2.0)])
    y = jnp.linspace(0.5, 1.5, 3)
    got = jax.vmap(grad, in_axes=(0, None))(xs, y)
    expected = [jnp.stack(g) for g in zip(*(grad(x, y) for x in xs), strict=True)]

    for g, e in zip(got, expected, strict=True):
        assert g.shape == e.shape
        np.testing.assert_allclose(g, e, rtol=1e-6)


# (in_axes, argnums) of ``vmap(grad(loss))`` over ``loss(x, y)``.
VMAP_GRAD_CASES = {
    "all-batched": ((0, 0), (0, 1)),
    "shared-y": ((0, None), (0, 1)),
    "shared-y-only": ((0, None), 1),
}


def _vmap_of_grad(tess, vmap_method, case, nonlinear=True):
    """``vmap(grad(loss))`` and the per-example gradients it must return."""
    in_axes, argnums = VMAP_GRAD_CASES[case]

    def loss(x, y):
        out = apply_tesseract(tess, {"x": x, "y": y}, vmap_method=vmap_method)
        result = out["result"]
        return (jnp.sin(result) ** 2).sum() if nonlinear else result.sum()

    grad = jax.grad(loss, argnums=argnums)
    xs = jnp.stack([jnp.linspace(-1.0, 1.0, 3) * s for s in (0.5, 1.0, 1.5, 2.0)])
    ys = jnp.stack([jnp.linspace(0.5, 1.5, 3) + s for s in (0.0, 0.1, 0.2, 0.3)])
    if in_axes[1] is None:
        ys = jnp.broadcast_to(ys[0], ys.shape)
    y = ys if in_axes[1] == 0 else ys[0]
    per_example = [grad(x_i, y_i) for x_i, y_i in zip(xs, ys, strict=True)]
    expected = jax.tree.map(lambda *g: jnp.stack(g), *per_example)
    return jax.jit(jax.vmap(grad, in_axes=in_axes)), (xs, y), expected


@pytest.mark.parametrize("nonlinear", [True, False], ids=["nonlinear", "linear"])
@pytest.mark.parametrize("case", list(VMAP_GRAD_CASES))
@pytest.mark.parametrize(
    "vmap_method", ["sequential", "auto_experimental", "expand_dims", "broadcast_all"]
)
def test_vmap_of_grad_gives_per_example_gradients(
    batched_tess, vmap_method, case, nonlinear
):
    """``vmap(grad(f))`` must match one ``grad(f)`` per example.

    A loss nonlinear in the output gives each example its own cotangent, so
    the vjp bind sees batched cotangents, not just batched primals. A shared
    (unbatched) ``y`` that is differentiated must still get one gradient per
    example, not their sum over the batch.
    """
    fn, args, expected = _vmap_of_grad(batched_tess, vmap_method, case, nonlinear)
    got = fn(*args)

    for g, e in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
        assert g.shape == e.shape
        np.testing.assert_allclose(g, e, rtol=1e-6)


@pytest.mark.parametrize("case", list(VMAP_GRAD_CASES))
@pytest.mark.parametrize(
    "vmap_method", ["sequential", "auto_experimental", "expand_dims", "broadcast_all"]
)
def test_vmap_of_grad_vjp_request_count(batched_tess, monkeypatch, vmap_method, case):
    """Count the ``vector_jacobian_product`` requests of one ``vmap(grad(f))``.

    The vectorized methods send one batched request. A shared ``y`` that is
    differentiated is broadcast to the batch first, so that it gets one
    gradient per example.
    """
    calls = []
    orig = batched_tess.vector_jacobian_product

    def spy(**kwargs):
        calls.append((kwargs["inputs"]["x"].shape, kwargs["inputs"]["y"].shape))
        return orig(**kwargs)

    monkeypatch.setattr(batched_tess, "vector_jacobian_product", spy)

    fn, args, _ = _vmap_of_grad(batched_tess, vmap_method, case)
    calls.clear()
    fn(*args)

    expected = [((3,), (3,))] * 4 if vmap_method == "sequential" else [((4, 3), (4, 3))]
    assert calls == expected


@pytest.mark.parametrize(
    "vmap_method", ["sequential", "auto_experimental", "expand_dims", "broadcast_all"]
)
def test_jacrev_vjp_requests(batched_tess, monkeypatch, vmap_method):
    """``jacrev`` pulls back one cotangent per output element through the VJP."""
    x = jnp.linspace(-1.0, 1.0, 3)
    y = jnp.linspace(0.5, 1.5, 3)

    def f(x):
        return apply_tesseract(
            batched_tess,
            {"x": x, "y": y},
            vmap_method=vmap_method,
            materialize_jacobian=False,
        )["result"]

    expected = jax.jacfwd(f)(x)
    calls = []
    orig = batched_tess.vector_jacobian_product

    def spy(**kwargs):
        calls.append((kwargs["inputs"]["x"].shape, kwargs["inputs"]["y"].shape))
        return orig(**kwargs)

    monkeypatch.setattr(batched_tess, "vector_jacobian_product", spy)
    np.testing.assert_allclose(jax.jacrev(f)(x), expected, rtol=1e-6)
    # y is not differentiated, so only broadcast_all broadcasts it to the batch.
    expected_calls = {
        "sequential": [((3,), (3,))] * 3,
        "auto_experimental": [((3, 3), (1, 3))],
        "expand_dims": [((3, 3), (1, 3))],
        "broadcast_all": [((3, 3), (3, 3))],
    }
    assert calls == expected_calls[vmap_method]


def test_list_index_survives_static_pruning():
    """Regression test: a list path keeps its index when siblings are static.

    ``unflatten_args(..., remove_static_args=True)`` replaces non-differentiated
    leaves with ``None``, and ``pytree_to_path_dict`` derives list paths
    positionally. Dropping the ``None`` entries therefore renumbered the
    survivors, so a tangent for ``w[1]`` was shipped to the Tesseract under the
    path ``w.[0]`` — a silently wrong forward-mode gradient.

    ``None`` is an empty pytree node in JAX, so it contributes no leaf either
    way; keeping it is what preserves the sibling index.

    See https://github.com/pasteurlabs/tesseract-jax/issues/235.
    """
    from tesseract_jax.tree_util import pytree_to_path_dict, unflatten_args

    tree = {"w": [jnp.zeros(3), jnp.ones(3)]}
    leaves, treedef = jax.tree.flatten(tree)

    # w[0] static, w[1] differentiated.
    result = unflatten_args(
        array_args=(leaves[1],),
        static_args=(leaves[0],),
        input_pytreedef=treedef,
        static_input_mask=(True, False),
        remove_static_args=True,
    )

    # schema_paths mirrors the OpenAPI ``differentiable_arrays`` mapping.
    flat = pytree_to_path_dict(result, {"w.[]": {}})
    assert list(flat) == ["w.[1]"]


@pytest.mark.parametrize("use_jit", [False, True], ids=["nojit", "jit"])
def test_pytree_tesseract_jvp_preserves_list_order(
    pytree_tess, pytree_tess_inputs, use_jit
):
    """Regression test: JVP w.r.t. a non-zero list index only.

    ``merge_dicts`` concatenates lists diffable-first, so the parametrised
    ``delta.1`` case in this file puts the traced array back at index 0 — the
    one position where renumbering is invisible. Building the list in its
    original order is what exercises the bug.

    See https://github.com/pasteurlabs/tesseract-jax/issues/235.
    """
    d0 = pytree_tess_inputs["delta"][0]
    d1 = pytree_tess_inputs["delta"][1]

    def f(d1_):
        inputs = {**pytree_tess_inputs, "delta": [d0, d1_]}
        return apply_tesseract(pytree_tess, inputs=inputs)["result"]

    def f_raw(d1_):
        inputs = {**pytree_tess_inputs, "delta": [d0, d1_]}
        return pytree_apply_impl(inputs)["result"]

    tangent = jnp.ones_like(d1)
    jvp = (
        jax.jit(lambda p, t: jax.jvp(f, (p,), (t,))[1])
        if use_jit
        else (lambda p, t: jax.jvp(f, (p,), (t,))[1])
    )

    _, expected = jax.jvp(f_raw, (d1,), (tangent,))
    np.testing.assert_allclose(jvp(d1, tangent), expected, rtol=1e-5)


def test_gather_tesseract_integer_io(gather_tess):
    """Differentiate a Tesseract whose schema carries integer arrays.

    ``indices`` is a non-differentiable integer input, so the vjp fills a
    discarded slot for it; ``count`` is a non-differentiable integer output, so
    the jvp fills one too. Filling either must stay warning-free, since
    ``filterwarnings = ["error"]`` turns a warning raised inside the host
    callback into an opaque ``CpuCallback`` failure. See issue #258.
    """
    weights = np.array([1.0, 2.0, 3.0], dtype="float32")
    indices = np.array([0, 2, 2], dtype="int32")

    def loss(weights, indices):
        out = apply_tesseract(
            gather_tess, inputs=dict(weights=weights, indices=indices)
        )
        return jnp.sum(out["gathered"])

    # `indices` reaches the vjp slot only while traced, since static_input_mask
    # keys off tracer-ness -- hence jit rather than eager grad.
    grad = jax.jit(jax.grad(loss, argnums=0))(weights, indices)
    np.testing.assert_allclose(grad, [1.0, 0.0, 2.0], rtol=1e-6)

    # JAX supplies float0 as the cotangent of an integer input.
    _, vjp_fn = jax.vjp(loss, weights, indices)
    assert vjp_fn(jnp.float32(1.0))[1].dtype == jax.dtypes.float0

    def apply_fn(weights):
        return apply_tesseract(
            gather_tess, inputs=dict(weights=weights, indices=indices)
        )

    primals, tangents = jax.jvp(apply_fn, (weights,), (np.ones_like(weights),))
    np.testing.assert_allclose(primals["gathered"], [1.0, 3.0, 3.0], rtol=1e-6)
    np.testing.assert_allclose(tangents["gathered"], [1.0, 1.0, 1.0], rtol=1e-6)


@pytest.mark.parametrize("use_jit", [True, False])
def test_nondiff_output_into_nondiff_input(gather_tess, vectoradd_tess, use_jit):
    """Chaining a non-differentiable output into a non-differentiable input.

    The error names stop_gradient as the fix, and the fix gives the gradient of
    the differentiable path. See #295.
    """
    weights = np.array([1.0, 2.0, 3.0], dtype="float32")
    indices = np.array([0, 2, 2], dtype="int32")

    def loss(weights, stop):
        out = apply_tesseract(
            gather_tess, inputs=dict(weights=weights, indices=indices)
        )
        b = jax.lax.stop_gradient(out["magnitude"]) if stop else out["magnitude"]
        return apply_tesseract(vectoradd_tess, inputs=dict(a=out["gathered"], b=b))[
            "c"
        ].sum()

    grad_fn = jax.grad(loss)
    if use_jit:
        grad_fn = jax.jit(grad_fn, static_argnums=1)

    with pytest.raises(
        ValueError, match=r"another Tesseract.*Differentiable.*stop_gradient"
    ):
        grad_fn(weights, False)

    np.testing.assert_allclose(grad_fn(weights, True), [1.0, 0.0, 2.0], rtol=1e-6)


@pytest.mark.parametrize("use_jit", [True, False])
def test_discarded_tangent_fill_value(gather_tess, use_jit):
    """A non-differentiable output's tangent is a slot the caller can read.

    ``jax.jvp`` returns it directly, so its dtype and value are observable and
    follow the rule in ``_compute_discarded_fill`` for the inexact dtypes:
    whatever ``0/0`` yields, NaN in every component. An integer output has no
    tangent space, so its slot is the symbolic zero JAX itself uses for integer
    values, of dtype ``float0``. ``gather_tess`` carries one such output per
    dtype class.
    """
    weights = np.array([1.0, 2.0, 3.0], dtype="float32")
    indices = np.array([0, 2, 2], dtype="int32")

    def apply_fn(weights):
        return apply_tesseract(
            gather_tess, inputs=dict(weights=weights, indices=indices)
        )

    def jvp_fn(w, dw):
        return jax.jvp(apply_fn, (w,), (dw,))

    if use_jit:
        jvp_fn = jax.jit(jvp_fn)

    _, tangents = jvp_fn(weights, np.ones_like(weights))

    # the differentiable output keeps its real tangent
    np.testing.assert_allclose(tangents["gathered"], [1.0, 1.0, 1.0], rtol=1e-6)

    magnitude = np.asarray(tangents["magnitude"])
    assert magnitude.dtype == np.float32
    assert np.isnan(magnitude).all()

    phase = np.asarray(tangents["phase"])
    assert phase.dtype == np.complex64
    assert np.isnan(phase.real).all()
    assert np.isnan(phase.imag).all(), "complex slots are poisoned in imag too"

    count = np.asarray(tangents["count"])
    assert count.dtype == jax.dtypes.float0
    assert count.shape == (3,)


@pytest.mark.parametrize("materialize_jacobian", [None, False])
@pytest.mark.parametrize("jac", [jax.jacfwd, jax.jacrev])
def test_jacobian_with_integer_output(gather_tess, jac, materialize_jacobian):
    """``jacfwd`` / ``jacrev`` of a Tesseract with integer outputs.

    With ``None`` the call goes through the ``jacobian`` endpoint, whose path
    builds the discarded tangent of every non-differentiable output itself.
    Filling an integer one with NaN would emit a RuntimeWarning while the call
    is traced, which ``filterwarnings = ["error"]`` turns into a failure.
    """
    weights = np.array([1.0, 2.0, 3.0], dtype="float32")
    indices = np.array([0, 2, 2], dtype="int32")

    def gathered(weights):
        return apply_tesseract(
            gather_tess,
            inputs=dict(weights=weights, indices=indices),
            vmap_method="sequential",
            materialize_jacobian=materialize_jacobian,
        )["gathered"]

    got = jax.jit(jac(gathered))(weights)
    np.testing.assert_array_equal(got, np.eye(3, dtype="float32")[indices])


@pytest.mark.parametrize("use_jit", [True, False])
def test_integer_output_feeds_integer_input(gather_tess, use_jit):
    """An integer output can be chained into another call's integer input.

    Its tangent is a symbolic zero, so the second call sees no tangent on its
    non-differentiable input.
    """
    weights = np.array([1.0, 2.0, 3.0], dtype="float32")
    indices = np.array([0, 2, 2], dtype="int32")

    def chained(w):
        count = apply_tesseract(gather_tess, inputs=dict(weights=w, indices=indices))
        return apply_tesseract(
            gather_tess, inputs=dict(weights=w, indices=count["count"])
        )

    def jvp_fn(w, dw):
        return jax.jvp(chained, (w,), (dw,))

    if use_jit:
        jvp_fn = jax.jit(jvp_fn)

    primals, tangents = jvp_fn(weights, np.ones_like(weights))
    np.testing.assert_allclose(primals["gathered"], weights[[1, 0, 2]], rtol=1e-6)
    np.testing.assert_allclose(tangents["gathered"], [1.0, 1.0, 1.0], rtol=1e-6)


@pytest.mark.parametrize("use_jit", [True, False])
def test_unused_output_cotangent_is_not_requested(
    zero_cotangent_tess, use_jit, monkeypatch
):
    """An output with a symbolic-zero cotangent is skipped in the vjp (issue #4).

    ``unsafe`` has a NaN gradient at x = 0. Differentiating a loss that uses only
    ``safe`` leaves ``unsafe``'s cotangent a symbolic zero, so it must neither be
    instantiated to dense zeros nor requested -- otherwise its NaN gradient
    poisons the result.
    """
    x = jnp.zeros(3, dtype="float64")

    captured: dict[str, list] = {}
    orig = zero_cotangent_tess.vector_jacobian_product

    def spy(*, inputs, vjp_inputs, vjp_outputs, cotangent_vector):
        captured["vjp_outputs"] = sorted(vjp_outputs)
        return orig(
            inputs=inputs,
            vjp_inputs=vjp_inputs,
            vjp_outputs=vjp_outputs,
            cotangent_vector=cotangent_vector,
        )

    monkeypatch.setattr(zero_cotangent_tess, "vector_jacobian_product", spy)

    def loss(x):
        return apply_tesseract(zero_cotangent_tess, dict(x=x))["safe"].sum()

    if use_jit:
        loss = jax.jit(loss)

    grad = np.asarray(jax.grad(loss)(x))
    np.testing.assert_array_equal(grad, [2.0, 2.0, 2.0])
    # `unsafe` carries a symbolic-zero cotangent, so it is dropped from the bind
    # operands and never sent to the endpoint.
    assert captured["vjp_outputs"] == ["safe"]


def test_used_output_cotangent_is_still_requested(zero_cotangent_tess):
    """Using ``unsafe`` too must still request it, so pruning is not over-eager."""
    x = jnp.zeros(3, dtype="float64")

    def loss(x):
        out = apply_tesseract(zero_cotangent_tess, dict(x=x))
        return out["safe"].sum() + out["unsafe"].sum()

    grad = np.asarray(jax.grad(loss)(x))
    assert np.isinf(grad).all()


@pytest.mark.parametrize(
    "explicit,templates,expected",
    [
        (["params", "plain"], ["params.{}"], "params.{plain}"),
        (["params", "a/b"], ["params.{}"], "params.{a/b}"),
        (["params", "layer.0.weight"], ["params.{}"], "params.{layer.0.weight}"),
        # Braces and backslashes in a key are escaped, and a key that looks
        # braced or like the wildcard is still a raw key.
        (["params", "a{b}"], ["params.{}"], r"params.{a\{b\}}"),
        (["params", "a\\b"], ["params.{}"], r"params.{a\\b}"),
        (["params", "{x}"], ["params.{}"], r"params.{\{x\}}"),
        (["params", "{}"], ["params.{}"], r"params.{\{\}}"),
        # Re-merging a path this function produced must not brace it twice,
        # which batching relies on.
        ("params.{layer.0.weight}", ["params.{}"], "params.{layer.0.weight}"),
        (r"params.{\{x\}}", ["params.{}"], r"params.{\{x\}}"),
    ],
)
def test_merge_path_keeps_dotted_dict_keys_whole(explicit, templates, expected):
    """A dict key may contain dots, and the key is where the path ends.

    Joining the segments first and splitting again cannot tell
    {"a": {"b.c": v}} from {"a": {"b": {"c": v}}}, so a dotted key used to
    miss its template and be reported as a non-differentiable input.
    """
    from tesseract_jax.tree_util import _merge_path

    path, template = _merge_path(explicit, templates)
    assert path == expected
    assert template == templates[0]


@pytest.mark.parametrize(
    "key", ["plain", "layer.0.weight", "a{b", "a}b", "{x}", "{}", "a\\b"]
)
def test_grad_reaches_a_dotted_dict_key(dict_key_tess, key):
    """End to end: a key with dots, braces or backslashes still gets its gradient."""
    inputs = {"params": {key: jnp.ones(3, dtype=jnp.float32)}}
    grads = jax.grad(lambda x: apply_tesseract(dict_key_tess, x)["result"].sum())(
        inputs
    )
    np.testing.assert_allclose(np.asarray(grads["params"][key]), np.full(3, 2.0))


def test_grad_wrt_float64_dict_value(dict_key_tess):
    inputs = {"params": {"w": jnp.ones(3, dtype=jnp.float64)}}
    grads = jax.grad(lambda x: apply_tesseract(dict_key_tess, x)["result"].sum())(
        inputs
    )
    assert grads["params"]["w"].dtype == np.float64
    np.testing.assert_allclose(np.asarray(grads["params"]["w"]), np.full(3, 2.0))


def test_discarded_fill_table_covers_every_schema_dtype(vectoradd_tess):
    """The fill table must cover every dtype a Tesseract schema can declare.

    Cross-checked against tesseract-core's own ``dtype`` enum rather than our
    copy of it, so this fails if tesseract-core grows a dtype and the table is
    not updated -- at which point the lookup would silently fall back to a
    computed value instead of the tabulated one.
    """
    from tesseract_jax.tesseract_compat import _DISCARDED_FILL

    def _dtype_enums(node):
        """Walk an OpenAPI schema and yield every value of every dtype enum."""
        if isinstance(node, dict):
            if isinstance(node.get("enum"), list) and node.get("title") == "Dtype":
                yield from node["enum"]
            for value in node.values():
                yield from _dtype_enums(value)
        elif isinstance(node, list):
            for value in node:
                yield from _dtype_enums(value)

    declared = {np.dtype(name) for name in _dtype_enums(vectoradd_tess.openapi_schema)}
    assert declared, "no dtype enum found in the OpenAPI schema"
    assert declared <= set(_DISCARDED_FILL), (
        f"dtypes missing from _DISCARDED_FILL: {sorted(map(str, declared - set(_DISCARDED_FILL)))}"
    )


_DTYPE_FIELDS_API = """
from pydantic import BaseModel
from tesseract_core.runtime import Array


class InputSchema(BaseModel):
    f32: Array[(None,), "float32"]
    f64: Array[(None,), "float64"]
    i32: Array[(None,), "int32"]
    c64: Array[(None,), "complex64"]
    open: Array[(None,), None]
    opt: Array[(None,), "float32"] | None = None
    d: dict[str, Array[(None,), "float32"]]


class OutputSchema(BaseModel):
    y: Array[(None,), "float32"]


def apply(inputs):
    return OutputSchema(y=inputs.f32)
"""


@pytest.fixture(scope="module")
def dtype_fields_schemas(tmp_path_factory):
    from tesseract_core import Tesseract

    api = tmp_path_factory.mktemp("dtype_fields") / "tesseract_api.py"
    api.write_text(_DTYPE_FIELDS_API)
    return Tesseract.from_tesseract_api(api).openapi_schema


@pytest.mark.parametrize(
    "field, src, expected",
    [
        ("f32", "float64", "float32"),  # float narrowing: cast
        ("f32", "int32", "float32"),  # int to float: cast
        ("f32", "float16", "float32"),  # widening: cast
        ("f64", "float32", "float64"),  # widening (x64 is on in the tests): cast
        ("i32", "int16", "int32"),  # safe int widening: cast
        ("i32", "int64", "int64"),  # int narrowing: left to tesseract-core
        ("i32", "uint32", "uint32"),  # sign change: left to tesseract-core
        ("i32", "float32", "float32"),  # float to int: left to tesseract-core
        ("c64", "float64", "complex64"),  # real to complex: cast
        ("open", "int8", "int8"),  # no declared dtype: untouched
        ("opt", "float64", "float32"),  # optional array field: cast
    ],
)
def test_inputs_cast_to_schema_dtype(dtype_fields_schemas, field, src, expected):
    from tesseract_jax.primitive import _validate_and_coerce_inputs

    schemas = dtype_fields_schemas
    out = _validate_and_coerce_inputs({field: jnp.ones(3, dtype=src)}, schemas)
    assert out[field].dtype == np.dtype(expected)


def test_dict_field_values_cast_to_schema_dtype(dtype_fields_schemas):
    from tesseract_jax.primitive import _validate_and_coerce_inputs

    schemas = dtype_fields_schemas
    out = _validate_and_coerce_inputs(
        {"d": {"a": jnp.ones(3, dtype=jnp.float64), "b": np.ones(2, dtype=np.int32)}},
        schemas,
    )
    assert out["d"]["a"].dtype == np.float32
    assert out["d"]["b"].dtype == np.float32


def test_64bit_field_not_cast_without_x64(dtype_fields_schemas):
    """JAX cannot represent a Float64 field's dtype with x64 off, so leave the input.

    tesseract-core widens it on the host path instead.
    """
    from tesseract_jax.primitive import _validate_and_coerce_inputs

    schemas = dtype_fields_schemas
    jax.config.update("jax_enable_x64", False)
    try:
        out = _validate_and_coerce_inputs(
            {"f64": jnp.ones(3, dtype=jnp.float32)},
            schemas,
        )
    finally:
        jax.config.update("jax_enable_x64", True)
    assert out["f64"].dtype == np.float32


_NESTED_FIELDS_API = """
from typing import NamedTuple

from pydantic import BaseModel
from tesseract_core.runtime import Array, Differentiable

A = Differentiable[Array[(None,), "float32"]]


class NT(NamedTuple):
    a: A
    b: A


class Sub(BaseModel):
    x: A


class InputSchema(BaseModel):
    lst: list[A] = []
    tup: tuple[A, A]
    nt: NT
    d: dict[str, A] = {}
    dl: dict[str, list[A]] = {}
    dm: dict[str, Sub] = {}
    sub: Sub
    opt_sub: Sub | None = None
    u: Sub | A
    lo: list[A | None] = []
    plain: Array[(None,), "float32"]


class OutputSchema(BaseModel):
    y: A


def apply(inputs):
    return OutputSchema(y=inputs.plain)
"""


@pytest.fixture(scope="module")
def nested_fields_schemas(tmp_path_factory):
    from tesseract_core import Tesseract

    api = tmp_path_factory.mktemp("nested_fields") / "tesseract_api.py"
    api.write_text(_NESTED_FIELDS_API)
    return Tesseract.from_tesseract_api(api).openapi_schema


_X64 = np.ones(2, dtype=np.float64)


@pytest.mark.parametrize(
    "inputs, get",
    [
        ({"lst": [_X64]}, lambda o: o["lst"][0]),
        ({"tup": (_X64, _X64)}, lambda o: o["tup"][1]),
        ({"d": {"k": _X64}}, lambda o: o["d"]["k"]),
        ({"d": {"k": 1.5}}, lambda o: o["d"]["k"]),  # scalar coerced, then cast
        ({"dl": {"k": [_X64]}}, lambda o: o["dl"]["k"][0]),
        ({"dm": {"k": {"x": _X64}}}, lambda o: o["dm"]["k"]["x"]),
        ({"sub": {"x": _X64}}, lambda o: o["sub"]["x"]),
        ({"opt_sub": {"x": _X64}}, lambda o: o["opt_sub"]["x"]),
        ({"u": _X64}, lambda o: o["u"]),
        ({"u": {"x": _X64}}, lambda o: o["u"]["x"]),
        ({"lo": [None, _X64]}, lambda o: o["lo"][1]),
    ],
    ids=lambda v: next(iter(v)) if isinstance(v, dict) else "",
)
def test_nested_inputs_cast_to_schema_dtype(nested_fields_schemas, inputs, get):
    from tesseract_jax.primitive import _validate_and_coerce_inputs

    schemas = nested_fields_schemas
    out = _validate_and_coerce_inputs(inputs, schemas)
    assert get(out).dtype == np.float32


def test_namedtuple_input_cast_and_type_kept(nested_fields_schemas):
    from collections import namedtuple

    from tesseract_jax.primitive import _validate_and_coerce_inputs

    NT = namedtuple("NT", "a b")
    schemas = nested_fields_schemas
    out = _validate_and_coerce_inputs({"nt": NT(_X64, _X64)}, schemas)
    assert type(out["nt"]) is NT
    assert out["nt"].b.dtype == np.float32


def test_nested_list_for_array_rejected(nested_fields_schemas):
    from tesseract_jax.primitive import _validate_and_coerce_inputs

    schemas = nested_fields_schemas
    with pytest.raises(TypeError, match=r"Input 'd\.\{k\}' expects an array"):
        _validate_and_coerce_inputs({"d": {"k": [1.0, 2.0]}}, schemas)


def test_grad_wrt_float64_nested_inputs(pytree_tess, pytree_tess_inputs):
    """float64 inputs to nested ``Float32`` fields get float64 gradients (#292).

    The fields sit in dicts, a nested model and a list. JAX only accepts the
    Tesseract's float32 cotangents because the inputs are cast inside JAX.
    """
    inputs = jax.tree.map(lambda x: jnp.asarray(x, jnp.float64), pytree_tess_inputs)
    diff = {k: inputs[k] for k in ("alpha", "beta", "delta")}
    static = {k: inputs[k] for k in ("epsilon", "zeta")}

    def loss(diff):
        return apply_tesseract(pytree_tess, {**diff, **static})["result"].sum()

    grads = jax.jit(jax.grad(loss))(diff)
    assert {g.dtype for g in jax.tree.leaves(grads)} == {np.dtype(np.float64)}


_NAMEDTUPLE_GRAD_API = """
from typing import NamedTuple

import numpy as np
from pydantic import BaseModel
from tesseract_core.runtime import Array, Differentiable, Float32

A = Differentiable[Array[(None,), Float32]]


class NT(NamedTuple):
    a: A
    b: A


class InputSchema(BaseModel):
    nt: NT


class OutputSchema(BaseModel):
    y: A


def apply(inputs):
    return OutputSchema(y=2 * inputs.nt.a + 3 * inputs.nt.b)


def abstract_eval(abstract_inputs):
    return {"y": {"shape": abstract_inputs.nt.a.shape, "dtype": "float32"}}


def vector_jacobian_product(inputs, vjp_inputs, vjp_outputs, cotangent_vector):
    scale = {"nt.[0]": 2, "nt.[1]": 3}
    ct = np.asarray(cotangent_vector["y"])
    return {p: (scale[p] * ct).astype(np.float32) for p in vjp_inputs}
"""


def test_grad_wrt_float64_namedtuple_inputs(tmp_path):
    """NamedTuple members are cast too, and differentiable end to end."""
    from tesseract_core import Tesseract

    api = tmp_path / "tesseract_api.py"
    api.write_text(_NAMEDTUPLE_GRAD_API)
    tess = Tesseract.from_tesseract_api(api)

    def loss(a, b):
        return apply_tesseract(tess, {"nt": (a, b)})["y"].sum()

    x = jnp.ones(3, jnp.float64)
    ga, gb = jax.jit(jax.grad(loss, argnums=(0, 1)))(x, x)
    assert ga.dtype == gb.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(ga), np.full(3, 2.0))
    np.testing.assert_allclose(np.asarray(gb), np.full(3, 3.0))
