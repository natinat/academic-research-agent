"""Keep the test suite offline, including SDK transport regression tests."""
import os
import socket

import pytest

# Some production modules construct SDK clients during collection.
os.environ['OPENAI_API_KEY'] = 'offline-test-key'


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError('Network access blocked by the offline test suite')

    for name in ('connect', 'connect_ex'):
        monkeypatch.setattr(socket.socket, name, blocked)
    monkeypatch.setattr(socket, 'create_connection', blocked)
    monkeypatch.setattr(socket, 'getaddrinfo', blocked)
    monkeypatch.delenv('OPENALEX_API_KEY', raising=False)
