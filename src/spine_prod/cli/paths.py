"""Locate packaged resources for direct use outside sprod."""

import argparse

from spine_prod.paths import data_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(data_root())
