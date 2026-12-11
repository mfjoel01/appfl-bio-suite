"""APPFL where sites train in the browser: wire schema, storage layout, merge job, stand-ins.

Design: ``docs/coordinator/browserfl/``. What runs where:

- ``schema``, ``layout``: the files and API documents both teams agree on.
- ``merge``: the step 1 merge job (engine ``appfl``) for the platform's batch queue.
- ``formats``, ``aggregation``, ``storage``: what the merge job is built from.
- ``methylation``: the methylation experiment wired to that schema, coordinator side and
  the reference site trainer the browser's Wasm module mirrors.
- ``api``, ``daemon``, ``client``: local stand-ins for the platform's FL API, the
  platform's daemon and a site browser, so the whole round runs on one machine before staging.
"""

from .schema import SCHEMA_VERSION

__all__ = ["SCHEMA_VERSION"]
