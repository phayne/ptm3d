"""Monitor page of the workbench: the jobs and campaigns under the root folder.

Start it with ``python -m ptm_workbench.monitor --root DIR``. The server is
the workbench server with the monitor added: the Runs and Run pages are
served as before, and ``/monitor`` shows every :mod:`ptm.jobs` job and
:mod:`ptm.campaign` campaign under the root, updated live.

States are those :mod:`ptm.jobs` and :mod:`ptm.campaign` judge from the
job and campaign files; the monitor computes none of its own. The page
reads only, unless the server is started with ``--allow-stop``, which adds
one action: ask a job to stop at its next boundary.

The same server serves the New-model page at ``/new``
(:mod:`ptm_workbench.newmodel`): a standard model set up from a few
choices and reviewed in full. It launches the job only when the server is
started with ``--allow-run``.
"""
