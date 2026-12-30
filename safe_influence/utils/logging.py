# --------------------------------------------------------
# Copyright (c) 2023 Princeton University
# Email: kaichieh@princeton.edu
# Licensed under The MIT License [see LICENSE for details]
#
# Adapted from https://github.com/SafeRoboticsLab/simulators
# --------------------------------------------------------

import sys
import pickle


def save_obj(obj, filename, protocol=None):
  if protocol is None:
    protocol = pickle.HIGHEST_PROTOCOL
  with open(filename + '.pkl', 'wb') as f:
    pickle.dump(obj, f, protocol=protocol)


class PrintLogger(object):
  """
  This class redirects print statements to both console and a file.
  """

  def __init__(self, log_file):
    self.terminal = sys.stdout
    print('STDOUT will be forked to %s' % log_file)
    self.log_file = open(log_file, "a")

  def write(self, message):
    self.terminal.write(message)
    self.log_file.write(message)
    self.log_file.flush()

  def flush(self):
    self.terminal.flush()
    self.log_file.flush()
