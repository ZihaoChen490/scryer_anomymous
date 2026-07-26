import os
import os.path as osp
import time
import atexit
import csv

color2num = dict(
    gray=30,
    red=31,
    green=32,
    yellow=33,
    blue=34,
    magenta=35,
    cyan=36,
    white=37,
    crimson=38
)


def colorize(string, color, bold=False, highlight=False):
    """
    Colorize a string.
    """
    attr = []
    num = color2num[color]
    if highlight:
        num += 10
    attr.append(str(num))
    if bold:
        attr.append('1')
    return '\x1b[%sm%s\x1b[0m' % (';'.join(attr), string)


class Logger:
    """
    A general-purpose logger.
    adapted from https://github.com/openai/spinningup

    Makes it easy to save diagnostics, hyperparameter configurations, the
    state of a training run, and the trained model.
    """
    def __init__(
        self,
        output_dir=None,
        output_fname='progress.csv',
        exp_name=None,
        sig_digits=None,
    ):
        """
        Initialize a Logger.

        Args:
            output_dir (string): A directory for saving results to. If
                ``None``, defaults to a temp directory of the form
                ``/tmp/experiments/somerandomnumber``.

            output_fname (string): Name for the tab-separated-value file
                containing metrics logged throughout a training run.
                Defaults to ``progress_exp_name.txt``.

            exp_name (string): Experiment name. If you run multiple training
                runs and give them all the same ``exp_name``, the plotter
                will know to group them. (Use case: if you run the same
                hyperparameter configuration with multiple random seeds, you
                should give them all the same ``exp_name``.)
        """
        self.exp_name = exp_name
        self.sig_digits = sig_digits
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        self.output_file = open(osp.join(self.output_dir, output_fname), 'w', newline='')
        self.csv_writer = None
        atexit.register(self.output_file.close)
        print(colorize("Logging data to {}".format(self.output_file.name), 'green', bold=True))
        self.first_row = True
        self.log_headers = []
        self.log_current_row = {}

    def log_tabular(self, key, val):
        """
        Log a value of some diagnostic.

        Call this only once for each diagnostic quantity, each iteration.
        After using ``log_tabular`` to store values for each diagnostic,
        make sure to call ``dump_tabular`` to write them out to file and
        stdout (otherwise they will not get saved anywhere).
        """
        if self.first_row:
            self.log_headers.append(key)
        else:
            if key not in self.log_headers:
                # Skip late-introduced keys to avoid breaking log shape.
                return
        assert key not in self.log_current_row,\
            "You already set {} this iteration. Maybe you forgot to call dump_tabular()".format(key)
        self.log_current_row[key] = val

    def dump_tabular(self):
        """
        Write all of the diagnostics from the current iteration.

        Writes both to stdout, and to the output file.
        """
        display_headers = list(self.log_headers) if self.first_row else [
            key for key in self.log_headers if key in self.log_current_row
        ]
        vals = []
        key_lens = [len(key) for key in display_headers] if display_headers else [15]
        max_key_len = max(15, max(key_lens))
        keystr = '%' + '%d' % max_key_len
        fmt = "| " + keystr + "s | %15s |"
        n_slashes = 22 + max_key_len
        print("-" * n_slashes)
        for key in display_headers:
            val = self.log_current_row.get(key, "")
            valstr = "%8.3g" % val if hasattr(val, "__float__") else val
            print(fmt % (key, valstr))
            vals.append(val)
        print("-" * n_slashes, flush=True)

        if self.output_file is not None:
            def _fmt(v):
                if self.sig_digits is None:
                    return v
                try:
                    fv = float(v)
                except Exception:
                    return v
                # Keep NaN/Inf untouched; round finite values by significant digits.
                if fv != fv or fv in (float("inf"), float("-inf")):
                    return fv
                return float(f"{fv:.{int(self.sig_digits)}g}")
            if self.first_row:
                self.csv_writer = csv.DictWriter(
                    self.output_file, fieldnames=self.log_headers, extrasaction="ignore"
                )
                self.csv_writer.writeheader()
            row_out = {k: _fmt(v) for k, v in self.log_current_row.items()}
            self.csv_writer.writerow(row_out)
            self.output_file.flush()

        self.log_current_row.clear()
        self.first_row = False
