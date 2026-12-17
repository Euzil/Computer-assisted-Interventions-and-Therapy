"""Replay tracked ultrasound, CT and shadow-aware fusion for a project config."""
import sys

from _bootstrap import ROOT

sys.path.insert(0, str(ROOT / 'data/ct_volumes'))
from viewer import main

if __name__ == '__main__':
    main(default_port=5199, default_config=ROOT / 'configs/pancreas.yaml')
