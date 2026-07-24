"""Isolated research backends for the shared Occam graph representation.

Nothing in this package is imported by :mod:`semflow_sr.graph_flow` or the
mainline pipeline.  Experiments must opt in explicitly so their state and
checkpoint contracts cannot be confused with the product-simplex ODE.
"""

