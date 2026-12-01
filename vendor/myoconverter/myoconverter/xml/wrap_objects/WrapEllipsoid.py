""" Contains the `WrapEllipsoid` parser.

@author: Aleksi Ikkala
"""

from myoconverter.xml.wrap_objects.WrapObject import WrapObject
from myoconverter.xml.utils import str2vec

import numpy as np
from scipy.spatial.transform import Rotation

# MOTOR: an ellipsoid whose longest radius is more than this times its middle one is written as a cylinder along that
# axis (Seth 2019's ribcage, 74 x 170 x 70 mm, and deltoid surface, 40 x 91 x 30 mm); a rounder one as a sphere.
ELONGATED = 1.5


class WrapEllipsoid(WrapObject):
  """ This class parses and converts the OpenSim `WrapEllipsoid` XML element to MuJoCo. """

  def _parse(self, xml, **kwargs):
    """ This function handles the actual parsing and converting.

    :param xml: OpenSim `WrapEllipsoid` XML element
    :param kwargs: Optional keyword arguments
    :return: None
    """

    # Get orientation
    self._params["euler"] = str2vec(xml.find("xyz_body_rotation").text)

    # Get translation
    self._params["pos"] = str2vec(xml.find("translation").text)

    radii = str2vec(xml.find("dimensions").text)
    ordered = np.sort(radii)
    if ordered[2] > ELONGATED * ordered[1]:
      self._parse_cylinder(radii)
      return

    # Set type; only "cylinder" and "sphere" can be used for wrapping objects
    self._params["type"] = "sphere"

    # Get dimensions; use min or max of the radii? Or maybe mean of them?
    self._params["size"] = np.min(radii)

    # Calculate sidesite positions
    self._sidesite_pos = \
      {"+x": np.array([self.sidesite_dist()+self._params["size"], 0, 0]),
       "x": np.array([self.sidesite_dist()+self._params["size"], 0, 0]),
       "-x": np.array([-(self.sidesite_dist()+self._params["size"]), 0, 0]),
       "+y": np.array([0, self.sidesite_dist()+self._params["size"], 0]),
       "y": np.array([0, self.sidesite_dist()+self._params["size"], 0]),
       "-y": np.array([0, -(self.sidesite_dist()+self._params["size"]), 0]),
       "+z": np.array([0, 0, self.sidesite_dist()+self._params["size"]]),
       "z": np.array([0, 0, self.sidesite_dist()+self._params["size"]]),
       "-z": np.array([0, 0, -(self.sidesite_dist()+self._params["size"])])}

  def _parse_cylinder(self, radii):
    """ MOTOR: an elongated ellipsoid as a cylinder along its longest axis, its radius the mean of the other two, its
    half-length the longest radius. MuJoCo's cylinder lies along its own z axis, turned onto the ellipsoid's axis.

    :param radii: The ellipsoid's radii along its own x, y and z
    :return: None
    """
    self._params["type"] = "cylinder"
    longest = int(np.argmax(radii))
    others = [radii[index] for index in range(3) if index != longest]
    self._params["size"] = np.array([np.mean(others), radii[longest]])
    onto_axis = {0: Rotation.from_euler("y", 90, degrees=True), 1: Rotation.from_euler("x", -90, degrees=True),
                 2: Rotation.identity()}[longest]
    turned = Rotation.from_euler("XYZ", self._params["euler"]) * onto_axis
    self._params["euler"] = turned.as_euler("XYZ")
    radius = self._params["size"][0]
    self._sidesite_pos = \
      {"+x": np.array([self.sidesite_dist()+radius, 0, 0]),
       "x": np.array([self.sidesite_dist()+radius, 0, 0]),
       "-x": np.array([-(self.sidesite_dist()+radius), 0, 0]),
       "+y": np.array([0, self.sidesite_dist()+radius, 0]),
       "y": np.array([0, self.sidesite_dist()+radius, 0]),
       "-y": np.array([0, -(self.sidesite_dist()+radius), 0]),
       "+z": np.array([0, 0, self.sidesite_dist()+self._params["size"][1]]),
       "z": np.array([0, 0, self.sidesite_dist()+self._params["size"][1]]),
       "-z": np.array([0, 0, -(self.sidesite_dist()+self._params["size"][1])])}
