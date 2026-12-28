"""Automatically deny network access in repository and child Python processes."""

import socket


SOCKETS_DISABLED = True


def _deny_network(*args, **kwargs):
    raise OSError("network access is disabled by composable-slm-kit tests")


class NetworkBlockedSocket(socket.socket):
    """Keep socket a class for ssl.SSLSocket while denying network operations."""

    connect = _deny_network
    connect_ex = _deny_network
    sendto = _deny_network
    sendmsg = _deny_network


socket.socket = NetworkBlockedSocket
socket.SocketType = NetworkBlockedSocket
socket.create_connection = _deny_network
socket.create_server = _deny_network
socket.getaddrinfo = _deny_network
socket.gethostbyname = _deny_network
socket.gethostbyname_ex = _deny_network
socket.gethostbyaddr = _deny_network
socket.getnameinfo = _deny_network
