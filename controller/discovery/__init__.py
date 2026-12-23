# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Read-only LAN discovery for the onboarding wizard; ``setup`` is its entry point.

These modules never change a node, never send a password, never read private key
contents, and never probe an address outside the private IPv4 ranges. Every probe
is bounded in host count, concurrency and time.
"""
