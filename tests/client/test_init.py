"""Tests for the public scheduler-client package API."""

from spine_prod.client import PBSClient, SlurmClient
from spine_prod.client.pbs import PBSClient as ConcretePBSClient
from spine_prod.client.slurm import SlurmClient as ConcreteSlurmClient


def test_client_package_exports_concrete_clients():
    assert PBSClient is ConcretePBSClient
    assert SlurmClient is ConcreteSlurmClient
