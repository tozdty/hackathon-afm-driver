"""
runner.py - the shared main() of the five problem scripts.

Every problem script defines solve(twin, log, opts) -> dict and ends with
    if __name__ == "__main__":
        run_main("p1_best_image", solve, add_args)
run_main reads the command line, connects to the twin, calls solve, prints the result and saves the logbook.
The harness calls solve() directly instead, with a BlindTwin.
"""
import argparse
import json
import sys
import time
import traceback

from . import instrument
from .logbook import Logbook


def run_main(name, solve, add_args=None, description=""):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--url", default=None, help="twin address (default: AFM_URL or https://smartafm.com)")
    ap.add_argument("--key", default=None, help="API key (default: the AFM_KEY environment variable)")
    ap.add_argument("--results", default="results", help="folder for the logbook")
    ap.add_argument("--quiet", action="store_true", help="print only the result")
    ap.add_argument("--delete-exploration", action="store_true",
                    help="delete this script's exploration runs on the server when done (the final run is kept)")
    if add_args:
        add_args(ap)
    opts = ap.parse_args()

    twin = instrument.connect(opts.url, opts.key)
    log = Logbook(name, opts.results, quiet=opts.quiet)
    t0 = time.time()
    try:
        result = solve(twin, log, opts)
        result["wall_seconds"] = round(time.time() - t0, 1)
        log.set("result", result)
        print(json.dumps(result, indent=2, default=str))
        return result
    except KeyboardInterrupt:
        log.note("interrupted")
        instrument.stop_leftovers(twin)
        sys.exit(1)
    except Exception as e:
        log.note("FAILED: " + "".join(traceback.format_exception(type(e), e, e.__traceback__)))
        instrument.stop_leftovers(twin)
        raise
    finally:
        folder = log.close()
        if not opts.quiet:
            print(f"logbook: {folder}")


def default_opts(**kw):
    """Options for calling solve() from the harness or a notebook, without a command line."""
    o = argparse.Namespace(url=None, key=None, results="results", quiet=False, delete_exploration=True)
    for k, v in kw.items():
        setattr(o, k, v)
    return o
