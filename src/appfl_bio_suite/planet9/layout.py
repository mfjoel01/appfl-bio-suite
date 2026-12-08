"""Where every file of a Planet 9 federation lives, relative to the federation root.

::

    federation.json                         daemon state (local stand-in only)
    models/v000011/model.bin                published version 11
    models/v000011/model.json               its ModelRef and provenance
    rounds/r000012/round.json               the round manifest, written first
    rounds/r000012/updates/site-a/update.bin
    rounds/r000012/updates/site-a/meta.json
    rounds/r000012/output/model.bin         candidate version 12
    rounds/r000012/output/appfl-state.bin   server-optimizer state, if the aggregator has any
    rounds/r000012/result.json              written last; the daemon watches for it

Numbers are zero-padded so a plain listing sorts in order.
"""

from __future__ import annotations

import re

FEDERATION_KEY = "federation.json"
MODEL_FILE = "model.bin"
_MANIFEST = re.compile(r"^(?P<root>.*?)/?rounds/r(?P<round>\d{6})/round\.json$")


def round_dir(round_number: int) -> str:
    _check_number(round_number, minimum=1)
    return f"rounds/r{round_number:06d}/"


def manifest_key(round_number: int) -> str:
    return round_dir(round_number) + "round.json"


def result_key(round_number: int) -> str:
    return round_dir(round_number) + "result.json"


def updates_prefix(round_number: int) -> str:
    return round_dir(round_number) + "updates/"


def update_key(round_number: int, site_id: str) -> str:
    return f"{updates_prefix(round_number)}{site_id}/update.bin"


def meta_key(round_number: int, site_id: str) -> str:
    return f"{updates_prefix(round_number)}{site_id}/meta.json"


def output_prefix(round_number: int) -> str:
    return round_dir(round_number) + "output/"


def output_model_key(round_number: int) -> str:
    return output_prefix(round_number) + MODEL_FILE


def output_state_key(round_number: int) -> str:
    return output_prefix(round_number) + "appfl-state.bin"


def model_key(version: int) -> str:
    _check_number(version, minimum=0)
    return f"models/v{version:06d}/{MODEL_FILE}"


def model_info_key(version: int) -> str:
    _check_number(version, minimum=0)
    return f"models/v{version:06d}/model.json"


def split_manifest_uri(uri: str) -> tuple[str, int]:
    """``s3://b/p/fed/rounds/r000003/round.json`` -> (``s3://b/p/fed``, 3)."""
    match = _MANIFEST.match(uri)
    if not match or int(match["round"]) < 1:
        raise ValueError(f"{uri!r} is not a round manifest (.../rounds/rNNNNNN/round.json)")
    return match["root"], int(match["round"])


def site_of_update(key: str, round_number: int) -> str | None:
    """The site folder an object under ``updates/`` belongs to, or None if it is elsewhere."""
    prefix = updates_prefix(round_number)
    if not key.startswith(prefix):
        return None
    rest = key[len(prefix) :]
    return rest.split("/", 1)[0] if "/" in rest else None


def _check_number(value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"expected an integer >= {minimum}, got {value!r}")
    if value > 999_999:
        raise ValueError("round and version numbers stop at 999999")
