"""Uncertainty-aware remaining-useful-life (RUL) prediction on NASA C-MAPSS.

The package is the research core of the project. It has no dependency on the
streaming stack (Kafka, TimescaleDB); the streaming services import it to serve
the same models that the experiments evaluate.
"""

__version__ = "1.0.0"
