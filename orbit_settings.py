"""Frozen Mitsuba posterior schedule shared by every capture.

The schedule was sealed once (production freeze) and is never tuned per capture. Its SHA-256 is the hash of the
settings.json that ``orbit_posterior.py`` writes for these arguments; see docs/BENCHMARK.md.
"""

PRODUCTION = ["--epochs", "3", "--seeds", "17", "41", "73", "--base-resolution", "80", "--resolution", "160",
              "--base-spp", "2", "--spp", "6", "--variant", "cuda_ad_rgb"]
APPROVED_SETTINGS = "54dc16385b0aaefeb0f2ad0bd8c411b7cd9eb9024b7bb111768c72a2b20153d3"