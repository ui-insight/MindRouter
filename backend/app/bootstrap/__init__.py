"""Install-time commands: ``python -m backend.app.bootstrap {check,schema,admin}``.

``check``   checks the configuration (no database needed).
``schema``  says whether the database schema matches this release.
``admin``   creates the first admin account and prints its API key.

See ``python -m backend.app.bootstrap --help`` and deploy/DEPLOYMENT.md.
"""
