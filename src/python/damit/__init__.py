"""DAMIT asteroid shape models and spin states for PTM3D generic bodies.

Searches the Database of Asteroid Models from Inversion Techniques (DAMIT,
Durech et al., 2010), downloads a model's shape and spin state, writes the
shape as a Wavefront OBJ mesh and expresses the spin state as
``generic_body.spin`` keys.
"""

from .damit_client import DAMITClient
from .shape_converter import ShapeConverter

__all__ = ["DAMITClient", "ShapeConverter"]
