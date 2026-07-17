"""Compatibility imports for the centralized :mod:`spb_pipeline.db` API.

New code should import these names from :mod:`spb_pipeline.db`.  This module is
kept so saved JobHelper payloads and external beamtime scripts continue to
deserialize without modification.
"""

from spb_pipeline.db.emc import (  # noqa: F401
    BIN1_PIXELS,
    BIN4_PIXELS,
    EMCDatabase,
    build_database,
    main,
    open_databases,
)


def __getattr__(name: str):
    """Delegate legacy lazy database globals to their new home."""
    if name in {"emc_df", "bin1_db", "bin4_db"}:
        from spb_pipeline.db import emc

        return getattr(emc, name)
    raise AttributeError(name)


if __name__ == "__main__":
    main()
