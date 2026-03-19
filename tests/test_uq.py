from deams.utils.entropy import semantic_entropy


def test_semantic_entropy_clusters_samples() -> None:
    """Test that semantic entropy produces correct entropy for clustered samples."""
    ent = semantic_entropy(["red_block", "red_block", "blue_block", "red_block"])

    assert ent > 0.0
    # 3/4 red_block, 1/4 blue_block => entropy > 0
    assert ent < 1.0  # bounded

def test_semantic_entropy_uniform() -> None:
    """All distinct samples should have maximum entropy."""
    ent = semantic_entropy(["A", "B", "C", "D"])
    assert ent > 1.0  # High entropy for uniform

def test_semantic_entropy_identical() -> None:
    """Identical samples should have zero entropy."""
    ent = semantic_entropy(["A", "A", "A", "A"])
    assert ent == 0.0
