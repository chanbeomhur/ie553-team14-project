"""Dataset specifications and second-order solver configurations."""

from optimization.algorithm1 import Algorithm1Config, Algorithm1Solver
from optimization.irpn import IRPNConfig, IRPNSolver
from optimization.pnopt import PNOPTConfig, PNOPTSolver

DATASETS = {
    "colon-cancer": ("colon-cancer", (62, 2000), 124000),
    "leukemia": ("leu", (38, 7129), 270902),
    "duke": ("duke", (44, 7129), 313676),
    "rcv1_train.binary": ("rcv1_train.binary", (20242, 47236), 1498952),
}
SOLVERS = {
    "pnopt": (PNOPTSolver, PNOPTConfig, {}),
    "irpn-rho0": (IRPNSolver, IRPNConfig, {"rho": 0.0}),
    "irpn-rho0.5": (IRPNSolver, IRPNConfig, {"rho": 0.5}),
    "algorithm1-rho0.1": (Algorithm1Solver, Algorithm1Config, {"rho": 0.1}),
    "algorithm1-rho0.5": (Algorithm1Solver, Algorithm1Config, {"rho": 0.5}),
    "algorithm1-rho1": (Algorithm1Solver, Algorithm1Config, {"rho": 1.0}),
}
