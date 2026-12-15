# Localization error analysis

Paired differences over the same issues, with 95% bootstrap confidence intervals (10,000 resamples).

| Comparison | Metric | Δ (points) | 95% CI | Wins / losses / ties |
| --- | --- | --- | --- | --- |
| hybrid vs bm25 | file_r@5 | +15.0 | [+7.0, +23.0] | 17 / 2 / 81 |
| hybrid vs bm25 | chunk_mrr@10 | +6.0 | [-0.3, +12.6] | 32 / 13 / 55 |
| hybrid vs dense | file_r@5 | +9.0 | [+4.0, +15.0] | 9 / 0 / 91 |
| hybrid vs dense | chunk_mrr@10 | +1.8 | [-4.2, +7.7] | 21 / 18 / 61 |
| hybrid+graph vs hybrid | file_r@5 | -2.0 | [-5.0, +0.0] | 0 / 2 / 98 |
| hybrid+graph vs hybrid | chunk_mrr@10 | -1.0 | [-2.8, +1.0] | 5 / 24 / 71 |

## File recall@5 by repository

| Repository | Issues | bm25 | dense | hybrid | hybrid+graph |
| --- | --- | --- | --- | --- | --- |
| astropy/astropy | 1 | 100 | 100 | 100 | 100 |
| django/django | 34 | 62 | 62 | 79 | 74 |
| matplotlib/matplotlib | 11 | 73 | 82 | 91 | 91 |
| mwaskom/seaborn | 1 | 100 | 0 | 0 | 0 |
| pallets/flask | 1 | 100 | 100 | 100 | 100 |
| psf/requests | 4 | 50 | 75 | 75 | 75 |
| pydata/xarray | 2 | 50 | 50 | 50 | 50 |
| pylint-dev/pylint | 2 | 100 | 100 | 100 | 100 |
| pytest-dev/pytest | 7 | 57 | 71 | 71 | 71 |
| scikit-learn/scikit-learn | 4 | 75 | 100 | 100 | 100 |
| sphinx-doc/sphinx | 5 | 40 | 80 | 80 | 80 |
| sympy/sympy | 28 | 64 | 68 | 75 | 75 |

## Where the graph hurt (file recall@5, hybrid+graph < hybrid)

- `django__django-11815`
- `django__django-11964`
