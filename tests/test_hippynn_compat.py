"""Read older HIPPYNN checkpoints with the development package."""

import pytest

from alframework.ml_interfaces.hippynn.compat import checkpoints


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

    screening, _ = checkpoints().load_saved_tensors(str(structure), str(state), map_location="cpu")
    # The damping rises from zero to one over the first two angstroms.
    torch.testing.assert_close(screening(torch.tensor([0., 1., 3.]), 4.), torch.tensor([0., 0.5, 1.]))
