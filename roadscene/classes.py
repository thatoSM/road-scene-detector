"""The ONE list of classes. Every script and the notebook read from here.

The ORDER matters: YOLO stores class numbers, not names. Number 0 is "taxi",
number 1 is "bakkie", and so on. If you reorder this list after labelling,
all your labels silently point at the wrong class. Only ever append.
"""

CLASSES = [
    "taxi",         # minibus taxi
    "bakkie",       # pickup truck
    "pedestrian",
    "pothole",
    "robot",        # SA word for traffic light
    "donkey_cart",
]


def class_id(name: str) -> int:
    """Return the YOLO class number for a class name."""
    return CLASSES.index(name)
