"""Speech and background-noise scenarios for the English audio fixtures."""

from typing import Final

Phrase = tuple[str, str, tuple[str, ...], bool]

CI_TINY: Final[tuple[Phrase, ...]] = (
    (
        "ci001",
        "Before release, run the test suite inside the container.",
        ("test suite", "container"),
        True,
    ),
    (
        "ci002",
        "Commit the fix and push it to the release branch.",
        ("commit", "branch"),
        True,
    ),
    (
        "ci003",
        "The production deployment runs entirely on Kubernetes.",
        ("deployment", "Kubernetes"),
        True,
    ),
    (
        "ci004",
        "If the service fails again, check the Docker log.",
        ("Docker", "log"),
        True,
    ),
    (
        "ci005",
        "After the review, merge the change and clear the cache.",
        ("merge", "cache"),
        True,
    ),
)
CI_TINY_SILENCE: Final = ("silence_quiet", "silence_noise")
