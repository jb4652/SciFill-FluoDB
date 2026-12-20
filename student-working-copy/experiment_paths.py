"""Allow the student scripts to use a separate data and results directory."""

import os


def results_path(*parts):
    return os.path.join(os.environ.get("SCIFILL_STUDENT_RESULTS", os.path.expanduser("~/AC")), *parts)


def flame_path(*parts):
    if parts == ("FLAME/dataprocess/FluoDB.csv",) and "SCIFILL_STUDENT_DATA" in os.environ:
        return os.environ["SCIFILL_STUDENT_DATA"]
    return os.path.join(os.environ.get("SCIFILL_STUDENT_FLAME", os.path.expanduser("~/FLAME-main")), *parts)
