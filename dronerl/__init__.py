"""dronerl: drone de corrida com Reinforcement Learning (codigo de apoio dos notebooks).

Cada notebook escreve e explica o conceito novo da etapa; este pacote guarda as versoes
finais das etapas anteriores para que os notebooks seguintes possam importa-las.
"""
from . import controllers, physics, tracks, viz  # noqa: F401
from .physics import G  # noqa: F401

try:  # os ambientes dependem do gymnasium
    from . import envs  # noqa: F401
    from .envs import (PlanarQuadGoTo, PointMassGoTo, PointMassRace, QuadGoTo3D,  # noqa: F401
                       QuadRace3D, run_episode)
except ImportError:  # pragma: no cover
    pass

__version__ = "0.3.0"
