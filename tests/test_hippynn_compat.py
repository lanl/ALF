"""Read older HIPPYNN checkpoints and check kernel selection."""

import sys
from types import SimpleNamespace

import pytest

from alframework.ml_interfaces.hippynn import compat



def test_checkpoint_loads_screenings_saved_under_their_original_names(tmp_path, monkeypatch):
    """Old electrostatic members pickle both screening classes under hippynn.layers.physics."""
    pytest.importorskip("hippynn")
    import torch
    from hippynn.layers import physics
    from hippynn.layers.physics.coulomb import CombineScreenings, LocalDampingCosine

    # Write a real Torch archive with the two 0.1.3 names, even if a previous load registered them.
    structure, state = tmp_path / "experiment_structure.pt", tmp_path / "best_model.pt"
    for cls in (CombineScreenings, LocalDampingCosine):
        monkeypatch.setattr(physics, cls.__name__, cls, raising=False)
    with monkeypatch.context() as legacy:
        for cls in (CombineScreenings, LocalDampingCosine):
            legacy.setattr(cls, "__module__", physics.__name__)
        torch.save(CombineScreenings([LocalDampingCosine(alpha=2.0)]), structure)
    torch.save({}, state)
    for cls in (CombineScreenings, LocalDampingCosine):
        monkeypatch.delattr(physics, cls.__name__)

    screening, _ = compat.checkpoints().load_saved_tensors(str(structure), str(state), map_location="cpu")
    # The damping rises from zero to one over the first two angstroms.
    torch.testing.assert_close(screening(torch.tensor([0., 1., 3.]), 4.), torch.tensor([0., 0.5, 1.]))


def test_nested_ntk_kernel_selection_restores_premix_after_an_error(monkeypatch):
    """The inner selection can fail partway through replacing the outer block's kernels."""
    settings = SimpleNamespace(USE_PREMIX_KERNELS="triton", USE_INDEXMUL_KERNELS="auto")
    original = object(), object()
    kernels = SimpleNamespace(mixmsg=original[0], angsum=original[1])

    def select(active=True):
        assert active == "pytorch" and settings.USE_PREMIX_KERNELS == "pytorch"
        nested = kernels.mixmsg is not original[0]
        kernels.mixmsg, kernels.angsum = object(), object()
        if nested:
            raise RuntimeError("kernel selection failed")
        return active

    kernels.set_custom_kernels = select
    monkeypatch.setitem(sys.modules, "hippynn", SimpleNamespace(custom_kernels=kernels, settings=settings))
    with compat.plain_pytorch_kernels():
        outer = kernels.mixmsg, kernels.angsum
        assert settings.USE_PREMIX_KERNELS == "triton"
        with pytest.raises(RuntimeError, match="kernel selection failed"), compat.plain_pytorch_kernels():
            pytest.fail("selection should fail before scoring")
        assert (kernels.mixmsg, kernels.angsum) == outer
        assert settings.USE_PREMIX_KERNELS == "triton"
    assert (kernels.mixmsg, kernels.angsum) == original
