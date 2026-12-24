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


@pytest.mark.real_model
@pytest.mark.parametrize("index_name", ["PaddingIndexer.system_index", "system_index"],
                         ids=["index_before_charges", "index_after_charges"])
def test_member_loads_charge_nodes_saved_without_the_system_index(tmp_path, index_name):
    """Old charge nodes take only the features. HIPPYNN orders a graph by its nodes' names, so one with custom names
    can compute the charges before the system index."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("hippynn")
    from hippynn.experiment.assembly import TrainingModules
    from hippynn.graphs import GraphModule, inputs, networks, physics, targets
    from hippynn.graphs.nodes.tags import AtomIndexer

    from alframework.ml_interfaces.hippynn.interface import _load_member
    from tests.helpers.hippynn import TINY_NETWORK

    torch.manual_seed(4)
    species, positions = inputs.SpeciesNode(db_name="species"), inputs.PositionsNode(db_name="coordinates")
    network = networks.Hipnn("HIPNN", (species, positions), module_kwargs=dict(TINY_NETWORK), periodic=False)
    system_index = network.find_unique_relative(AtomIndexer).system_index
    system_index.name = index_name
    charge = targets.HChargeNode("HCharge", network)
    dipole = physics.DipoleNode("dipole", (charge, positions), db_name="dipole")
    hierarchicality = charge.children[2]  # Per atom. HIPPYNN has renamed this output.
    outputs = [charge.atom_charges, hierarchicality, dipole]
    # A water and a hydroxyl, padded to the same size.
    values = (torch.tensor([[8, 1, 1], [8, 1, 0]]),
              torch.tensor([[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
                            [[0.0, 0.0, 0.0], [0.0, 0.7, 0.68], [0.0, 0.0, 0.0]]]))
    expected = GraphModule([species, positions], outputs)(*values)
    links = [[node.name for node in nodes] for nodes in (charge.parents, charge.children)]

    # Return the node to its old form: one input, three outputs and no sum over systems.
    for parent in charge.parents[1:]:
        parent.children = tuple(child for child in parent.children if child is not charge)
    charge.parents, charge.children = charge.parents[:1], charge.children[:3]
    charge.torch_module._modules.pop("summer", None)
    model = GraphModule([species, positions], outputs)
    order = model.forward_output_list
    assert (order.index(charge) < order.index(system_index)) == (index_name == "system_index")

    torch.save(model.state_dict(), tmp_path / "best_model.pt")
    for parameter in model.parameters():
        parameter.data.zero_()  # The weights must come from best_model.pt.
    torch.save({"training_modules": TrainingModules(model, None, None)}, tmp_path / "experiment_structure.pt")

    loaded = _load_member(str(tmp_path), "cpu")
    for value, reference in zip(loaded(*values), expected, strict=True):
        torch.testing.assert_close(value, reference)
    [node] = [node for node in loaded.forward_output_list if node.name == "HCharge"]
    assert [[relative.name for relative in nodes] for nodes in (node.parents, node.children)] == links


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
