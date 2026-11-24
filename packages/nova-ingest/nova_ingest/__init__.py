"""Machine-data ingest for nova.

This package authors and publishes machine descriptions as Data Dictionary
IDSs. It sits left of the seam: it may import nova, and nova never imports it.
Everything here that converts a convention or authors machine data happens
once, at ingest, so the solver reads one convention from a written entry.
"""