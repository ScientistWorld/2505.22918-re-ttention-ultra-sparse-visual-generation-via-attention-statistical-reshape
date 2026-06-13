"""Compatibility stub for the official Re-ttention code snapshot."""


def apply_rotary_emb(*args, **kwargs):
    raise NotImplementedError(
        "The official Re-ttention snapshot did not include embeddings.py; "
        "use the local reproduction in method/ for runnable experiments."
    )
