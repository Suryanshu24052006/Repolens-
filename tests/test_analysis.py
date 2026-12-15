from repolens.evals.analysis import bootstrap_ci, by_repo, compare, repo_of


def _rows(pairs):
    out = []
    for i, (a, b) in enumerate(pairs):
        out.append({"instance_id": f"django__django-{i}", "system": "a", "m": a})
        out.append({"instance_id": f"django__django-{i}", "system": "b", "m": b})
    return out


def test_repo_of_strips_issue_number():
    assert repo_of("scikit-learn__scikit-learn-14087") == "scikit-learn/scikit-learn"
    assert repo_of("django__django-13230") == "django/django"


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    diffs = [1.0] * 30 + [0.0] * 70
    lo, hi = bootstrap_ci(diffs, seed=0)
    assert lo < 0.30 < hi and 0.15 < lo and hi < 0.45
    assert bootstrap_ci(diffs, seed=0) == (lo, hi)
    assert bootstrap_ci([0.5] * 10) == (0.5, 0.5)


def test_compare_counts_wins_losses_and_lists_losses():
    rows = _rows([(1, 0), (1, 0), (0, 1), (1, 1)])
    c = compare(rows, "a", "b", "m")
    assert (c["wins"], c["losses"], c["ties"], c["n"]) == (2, 1, 1, 4)
    assert abs(c["delta"] - 0.25) < 1e-9
    assert c["lost_on"] == ["django__django-2"]


def test_by_repo_groups_mean_metric_per_system():
    rows = [{"instance_id": "django__django-1", "system": "s", "m": 1.0},
            {"instance_id": "django__django-2", "system": "s", "m": 0.0},
            {"instance_id": "psf__requests-3", "system": "s", "m": 1.0}]
    assert by_repo(rows, "m") == {"django/django": {"s": (0.5, 2)}, "psf/requests": {"s": (1.0, 1)}}
