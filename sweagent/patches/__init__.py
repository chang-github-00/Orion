"""Patches for third-party libraries."""
from sweagent.patches.fix_swerex_timeout import patch_swerex_remote

# Auto-apply patches on import
patch_swerex_remote()
