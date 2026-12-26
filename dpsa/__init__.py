from .report_gen import generate_formulation_report
from .sdk import PolymerTopology, PolymerWorldModel, analyze_graph_rpa

__all__ = [
    "PolymerTopology",
    "PolymerWorldModel",
    "analyze_graph_rpa",
    "generate_formulation_report",
]

try:
    from .core import DPSA
    from .coupled import CoupledSimplex1D, CoupledSimplex3D
    from .polymer_v1 import DPSAPolymerV1, PolymerGraphEncoder
    from .polymer_v2 import DPSAPolymerV2, RousePolymerGNN, compute_rouse_laplacian_features
    from .polymer_v3 import (
        DPSAPolymerV3,
        RPAPolymerGNN,
        SingleShot3DFlowDecoder,
        CalibratedStressHead,
        compute_rpa_laplacian_features,
        pack_global_chem_v31,
    )
    from .bio import (
        DPSABio,
        CoupledResidueGraphDPSA,
        ExponentialResidueGraphDPSA,
        SingleShotBioFlowDecoder,
        SingleShot3DBackboneFlowDecoder,
        SingleShotAllAtom3DFlowDecoder,
        DPSAThermal,
        DPSAArrheniusCrossDomain,
        DPSAGNMCRPSModel,
        Continuous2DGMMHead,
        DPSAThermoDBModel,
        ResidueContactGNN,
        GraphDPSAv3Residue,
        SE3EquivariantFrameBlock,
        SE3CrossProtFrameFlow,
        bb_to_frames,
        rodrigues_exp,
        frames_to_bb,
        analytic_simplex_crps,
    )

    __all__ += [
        "DPSA",
        "CoupledSimplex1D",
        "CoupledSimplex3D",
        "DPSAPolymerV1",
        "PolymerGraphEncoder",
        "DPSAPolymerV2",
        "RousePolymerGNN",
        "compute_rouse_laplacian_features",
        "DPSAPolymerV3",
        "RPAPolymerGNN",
        "SingleShot3DFlowDecoder",
        "CalibratedStressHead",
        "compute_rpa_laplacian_features",
        "pack_global_chem_v31",
        "DPSABio",
        "CoupledResidueGraphDPSA",
        "ExponentialResidueGraphDPSA",
        "SingleShotBioFlowDecoder",
        "SingleShot3DBackboneFlowDecoder",
        "SingleShotAllAtom3DFlowDecoder",
        "DPSAThermal",
        "DPSAArrheniusCrossDomain",
        "DPSAGNMCRPSModel",
        "Continuous2DGMMHead",
        "DPSAThermoDBModel",
        "ResidueContactGNN",
        "GraphDPSAv3Residue",
        "SE3EquivariantFrameBlock",
        "SE3CrossProtFrameFlow",
        "bb_to_frames",
        "rodrigues_exp",
        "frames_to_bb",
        "analytic_simplex_crps",
    ]
except ImportError:
    pass

__version__ = "1.0.1"
