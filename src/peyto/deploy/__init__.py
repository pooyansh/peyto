"""The deployment layer: ``peyto.deploy.yaml``, its renderers and ``peyto-deploy``.

Services never import this package. They keep reading their environment and secrets (12-factor);
this package only produces what a target needs to start them.
"""
