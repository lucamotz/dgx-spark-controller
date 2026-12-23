# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Read-only upstream lookups for the recipe builder.

``huggingface`` pins a model link to a commit and estimates its memory fit;
``vllm_releases`` lists vLLM releases and pins one to an arm64 image digest;
``http`` is the only module that opens a connection.

Upstream responses are untrusted: every field is checked before it is returned, and
unusable shapes fail closed as ``CatalogError``. A result is a proposal that a
reviewed recipe and a live readiness check must still qualify.
"""
