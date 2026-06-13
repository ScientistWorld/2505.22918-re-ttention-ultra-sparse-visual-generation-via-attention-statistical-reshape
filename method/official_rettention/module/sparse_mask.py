"""Compatibility stub for the official Re-ttention code snapshot.

The upstream repository referenced this helper but did not include it in the
files fetched for this reproduction. The packaged benchmark does not import the
official snapshot; this function exists only so static import validation on a
fresh clone can succeed.
"""


def generate_adaptive_mask(*args, **kwargs):
    raise NotImplementedError(
        "The official Re-ttention snapshot did not include sparse_mask.py; "
        "use the local reproduction in method/ for runnable experiments."
    )
