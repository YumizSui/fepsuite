import subprocess
import unittest
from pathlib import Path


class PipelineArgumentTests(unittest.TestCase):
    helper = Path(__file__).resolve().parents[1] / "feprest/pipeline_helpers.zsh"

    def parse(self, *arguments):
        script = (
            'source "$1"; shift; '
            'parse_mdrun_arguments "$@" || exit $?; '
            'print -r -- "log=$MDRUN_LOG_BASENAME"; '
            'for value in "${MDRUN_MULTIDIR[@]}"; do '
            'print -r -- "dir=$value"; done'
        )
        result = subprocess.run(
            ["zsh", "-c", script, "zsh", str(self.helper), *arguments],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.splitlines()

    def test_single_directory_log_path(self):
        self.assertEqual(
            self.parse("-deffnm", "work/nptA"),
            ["log=work/nptA", "dir=."],
        )

    def test_multidir_stops_at_next_option(self):
        self.assertEqual(
            self.parse(
                "-deffnm", "prodrun", "-multidir", "rep0", "rep1",
                "-replex", "1000", "-rdd", "0.6",
            ),
            ["log=prodrun", "dir=rep0", "dir=rep1"],
        )

    def test_explicit_log_suffix_is_removed(self):
        self.assertEqual(
            self.parse("-l", "custom.log"),
            ["log=custom", "dir=."],
        )

    def test_missing_log_value_is_rejected(self):
        result = subprocess.run(
            [
                "zsh", "-c",
                'source "$1"; shift; parse_mdrun_arguments "$@"',
                "zsh", str(self.helper), "-deffnm",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Missing value", result.stderr)


if __name__ == "__main__":
    unittest.main()
