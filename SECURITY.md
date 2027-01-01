## Analysis environment

Install `requirements-analysis.txt`. Its Pillow moved from 12.3.0 to 13.0.0 after security advisories.

`recorded/analysis-environment.pins` is the byte-for-byte file of the saved results, and its hash stays in the
release manifest. It is a record, not something to install: it still names the old Pillow.
