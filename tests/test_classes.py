from roadscene.classes import CLASSES, class_id


def test_class_names_are_unique_and_yolo_friendly():
    assert len(CLASSES) == len(set(CLASSES))
    # No spaces: names end up in YAML and Label Studio XML.
    assert all(c == c.lower() and " " not in c for c in CLASSES)


def test_class_id_matches_position():
    assert class_id("taxi") == 0
    assert class_id("donkey_cart") == len(CLASSES) - 1
