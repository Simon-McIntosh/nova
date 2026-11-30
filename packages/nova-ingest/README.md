# nova-ingest

Authors and publishes machine descriptions as Data Dictionary IDSs.

This package is the left side of nova's IMAS seam. It may import `nova`; `nova`
never imports it. Machine-specific authoring, sources and convention conversion
live here so that everything the solver reads arrives from a written entry in a
single convention.